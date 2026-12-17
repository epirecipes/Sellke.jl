# ===========================================================================
# Level-1 Exact Final-Size Engine (SellkeFinalSize), Closed-Form beta_interval
# & Rao-Blackwellised Likelihood-Free Inference (ADR-002, ADR-004, ADR-005)
# ===========================================================================

"""
    SellkeFinalSize()

Time-free Level-1 Sellke least-closure final-size engine (ADR-002).
Uses lazy `O(Z)` Rényi order-statistic spacings (`LANE_Q_ORD`) for homogeneous classes
and sorted `LANE_Q_IND` thresholds for heterogeneous susceptibility classes.
Guaranteed pathwise identical to `SellkeIndividual()` run to extinction on all single-role
Level-1 models (`T1`–`T7a`, `T8`, `T9`, `T21`) under the same `SellkeNoise` (ADR-004);
on multi-role Level-1 models, both engines agree in distribution (`:counts` equivalence).
"""
struct SellkeFinalSize <: AbstractSellkeAlgorithm end

"""
    FinalSizeResult

Output of `final_size(...)` (Level-1 least-closure query, separate from trajectory `solve`).
"""
struct FinalSizeResult
    final_size::Dict{Symbol, Int}          # infections per driven class a ∈ D
    total_infected::Int                    # ∑_{a ∈ D} Z_a
    initial_susceptible::Dict{Symbol, Int} # n_a per driven class
    final_susceptible::Dict{Symbol, Int}   # n_a - Z_a per driven class
    severity::Dict{Symbol, Float64}        # cumulative person-time in each autonomous compartment
    effective_severity::Dict{Symbol, Float64} # infectivity-weighted severity ∑ ι_i ∫ 1{X_i(t)=u} dt
    total_pressure::Dict{Symbol, Float64}  # cumulative force-of-infection Λ_a per driven class
    min_margin::Float64                    # min |Q - Λ| across all threshold decisions (ADR-004)
    noise::AbstractSellkeNoise
    report::CompilationReport
end

"""
    BetaInterval

Exact parameter interval `[lo, hi)` (under the `Q <= Λ` crossing rule) on which a
fixed `SellkeNoise` tape produces observed final size `z_obs` (ADR-004).
"""
struct BetaInterval
    lo::Float64
    hi::Float64
    nonempty::Bool
    z_obs::Int
    noise::AbstractSellkeNoise
end

"""
    RaoBlackwellResult

Exact likelihood-free (Rao–Blackwellised) posterior summary from `beta_interval` tapes (ADR-004).
"""
struct RaoBlackwellResult
    z_obs::Int
    evidence_mean::Float64        # Unbiased marginal evidence estimate P(Z = z_obs)
    evidence_se::Float64          # Monte Carlo standard error of evidence_mean
    ess::Float64                  # Effective sample size (∑ w)^2 / ∑ w^2
    n_nonempty::Int               # Number of tapes with positive prior mass Π([lo_r, hi_r)) > 0
    weights::Vector{Float64}      # Exact prior interval masses Π([lo_r, hi_r))
    intervals::Vector{BetaInterval}
    samples::Vector{Float64}      # Conditional draws β_r ~ Truncated(prior, lo_r, hi_r) (NaN if empty)
end

# ---------------------------------------------------------------------------
# Internal helpers shared between SellkeFinalSize & SellkeIndividual
# ---------------------------------------------------------------------------

function _compile_species_heterogeneity(adapted::AdaptedSystem, param_values::Dict{Any, Float64})
    n_sp = length(adapted.species)
    sus_dists = Vector{Union{Nothing, UnivariateDistribution}}(nothing, n_sp)
    inf_dists = Vector{Union{Nothing, UnivariateDistribution}}(nothing, n_sp)
    meta = adapted.system_metadata
    if meta !== nothing && !isempty(meta.species_specs)
        p_sym = _param_symbol_dict(adapted, param_values)
        for (i, sp_name) in enumerate(adapted.species_names)
            spec = get(meta.species_specs, sp_name, nothing)
            if spec isa SpeciesSellkeSpec
                if spec.susceptibility !== nothing
                    sus_dists[i] = _eval_dist(spec.susceptibility, p_sym)
                end
                if spec.infectivity !== nothing
                    inf_dists[i] = _eval_dist(spec.infectivity, p_sym)
                end
            end
        end
    end
    return sus_dists, inf_dists
end

function _get_cached_auto_exits_vec(report::CompilationReport)::Vector{Union{Nothing, CompiledAutonomousExit}}
    c = report.cache
    v = Base.@lock c.lock c.auto_exits_vec
    v !== nothing && return v::Vector{Union{Nothing, CompiledAutonomousExit}}
    return Base.@lock _SYMBOLICS_LOCK begin
        v2 = Base.@lock c.lock c.auto_exits_vec
        v2 !== nothing && return v2::Vector{Union{Nothing, CompiledAutonomousExit}}
        dict = compile_autonomous_exits(report)
        n_sp = length(report.structural.adapted.species)
        vec = Vector{Union{Nothing, CompiledAutonomousExit}}(nothing, n_sp)
        for (k, val) in dict
            vec[k] = val
        end
        Base.@lock c.lock begin
            c.auto_exits_dict = dict
            c.auto_exits_vec = vec
        end
        vec
    end
end

function _get_cached_het_dists(report::CompilationReport)
    c = report.cache
    Base.@lock c.lock begin
        if c.het_dists === nothing
            c.het_dists = _compile_species_heterogeneity(report.structural.adapted, report.param_values)
        end
        return c.het_dists::Tuple{Vector{Union{Nothing, UnivariateDistribution}}, Vector{Union{Nothing, UnivariateDistribution}}}
    end
end

function _choose_entry_compartment(noise::AbstractSellkeNoise, P_row::AbstractVector{Float64},
                                   autonomous::Vector{Int}, entity_id::UInt64)::Union{Int, Nothing}
    nU = length(autonomous)
    nz_count = 0
    first_nz = 0
    @inbounds for j in 1:(nU + 1)
        if P_row[j] > 0.0
            nz_count += 1
            if nz_count == 1
                first_nz = j
            end
        end
    end
    nz_count == 0 && return nothing
    col = nz_count == 1 ? first_nz : draw_categorical(noise, P_row, entity_id, 1, 1)
    return col > nU ? nothing : @inbounds autonomous[col]
end

function _build_l1_auto_pos(n_sp::Int, l1::Level1Data)::Vector{Int}
    ap = zeros(Int, n_sp)
    for (idx, u_sp) in enumerate(l1.autonomous)
        ap[u_sp] = idx
    end
    return ap
end

@inline function _fs_safe_prod3(a::Float64, b::Float64, c::Float64)::Float64
    (a == 0.0 || b == 0.0 || c == 0.0) && return 0.0
    ab = a * b
    if isfinite(ab) && abs(ab) >= floatmin(Float64)
        abc = ab * c
        if isfinite(abc) && abs(abc) >= floatmin(Float64)
            return abc
        end
    end
    ma, ea = frexp(a)
    mb, eb = frexp(b)
    mc, ec = frexp(c)
    return ldexp((ma * mb) * mc, ea + eb + ec)
end

@inline function _fs_safe_prod4(a::Float64, b::Float64, c::Float64, d::Float64)::Float64
    (a == 0.0 || b == 0.0 || c == 0.0 || d == 0.0) && return 0.0
    ab = a * b
    cd = c * d
    if isfinite(ab) && abs(ab) >= floatmin(Float64) && isfinite(cd) && abs(cd) >= floatmin(Float64)
        p = ab * cd
        if isfinite(p) && abs(p) >= floatmin(Float64)
            return p
        end
    end
    ma, ea = frexp(a)
    mb, eb = frexp(b)
    mc, ec = frexp(c)
    md, ed = frexp(d)
    return ldexp((ma * mb) * (mc * md), ea + eb + ec + ed)
end

@inline function _fs_safe_prod3_exp(a::Float64, b::Float64, c::Float64, c_exp::Int)::Float64
    (a == 0.0 || b == 0.0 || c == 0.0) && return 0.0
    if c_exp == 0
        return _fs_safe_prod3(a, b, c)
    end
    (!isfinite(a) || !isfinite(b) || !isfinite(c)) && return (a * b) * c
    ma, ea = frexp(a)
    mb, eb = frexp(b)
    mc, ec = frexp(c)
    return ldexp((ma * mb) * mc, ea + eb + ec + c_exp)
end

@inline function _fs_add_scaled!(val::Vector{Float64}, ex::Vector{Int}, b::Int, m_in::Float64, e_in::Int)
    m_in > 0.0 || return nothing
    if isinf(m_in)
        val[b] = Inf
        ex[b] = 0
        return nothing
    end
    cur = val[b]
    isinf(cur) && return nothing
    if cur == 0.0
        val[b] = m_in
        ex[b] = e_in
        return nothing
    end
    ce = ex[b]
    if e_in >= ce
        sh = ce - e_in
        s = m_in + (sh >= -1074 ? ldexp(cur, sh) : 0.0)
        ms, es = frexp(s)
        val[b] = ms
        ex[b] = e_in + es
    else
        sh = e_in - ce
        s = cur + (sh >= -1074 ? ldexp(m_in, sh) : 0.0)
        ms, es = frexp(s)
        val[b] = ms
        ex[b] = ce + es
    end
    return nothing
end

@inline function _fs_add_prod4!(val::Vector{Float64}, ex::Vector{Int}, b::Int,
                                a::Float64, bb::Float64, c::Float64, d::Float64)
    (a > 0.0 && bb > 0.0 && c > 0.0 && d > 0.0) || return nothing
    if isinf(a) || isinf(bb) || isinf(c) || isinf(d)
        val[b] = Inf
        ex[b] = 0
        return nothing
    end
    ma, ea = frexp(a)
    mb, eb = frexp(bb)
    mc, ec = frexp(c)
    md, ed = frexp(d)
    mp, ep = frexp((ma * mb) * (mc * md))
    _fs_add_scaled!(val, ex, b, mp, ea + eb + ec + ed + ep)
    return nothing
end

@inline function _fs_pressure_reaches_het(λ_v::Float64, λ_e::Int, α::Float64, e::Float64)::Bool
    (α > 0.0 && λ_v > 0.0) || return false
    e <= 0.0 && return true
    (isinf(α) || isinf(λ_v)) && return true
    mα, eα = frexp(α)
    mp, ep = frexp(mα * λ_v)
    e_lhs = eα + λ_e + ep
    me, ee = frexp(e)
    return e_lhs > ee || (e_lhs == ee && mp >= me)
end

@inline function _fs_div_scaled_denom(e_rem::Float64, α::Float64, h::Float64, h_scale::Float64)::Float64
    e_rem <= 0.0 && return 0.0
    (α > 0.0 && h > 0.0 && h_scale > 0.0) || return Inf
    (!isfinite(α) || !isfinite(h) || !isfinite(h_scale)) && return 0.0
    me, ee = frexp(e_rem)
    mα, eα = frexp(α)
    mh, eh = frexp(h)
    ms, es = frexp(h_scale)
    denom = (mα * mh) * ms
    return ldexp(me / denom, ee - (eα + eh + es))
end

"""
Simulate one individual's complete autonomous sojourn through `U` starting from
`u_start`, accumulating raw and infectivity-weighted severity into `raw_sev` and
`eff_sev` (indexed by global species index), and returning its pressure contribution
vector `ΔΛ` (length `nD`) via `B`.
"""
function _accumulate_autonomous_case!(ΔΛ::Vector{Float64},
                                      raw_sev::Vector{Float64},
                                      eff_sev::Vector{Float64},
                                      u_start::Union{Int, Nothing},
                                      entity_id::UInt64,
                                      l1::Level1Data,
                                      inf_pos::Vector{Int},
                                      auto_exits::Vector{Union{Nothing, CompiledAutonomousExit}},
                                      inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
                                      noise::AbstractSellkeNoise;
                                      first_hop = nothing,
                                      auto_pos::Union{Nothing, Vector{Int}} = nothing,
                                      B_scale::Float64 = 1.0,
                                      max_hops::Int = 10_000_000,
                                      can_reach_inf_or_abs::Union{Nothing, BitVector} = nothing,
                                      closed_noninf_scc::Union{Nothing, Vector{Vector{Int}}} = nothing,
                                      ΔΛ_val::Union{Nothing, Vector{Float64}} = nothing,
                                      ΔΛ_exp::Union{Nothing, Vector{Int}} = nothing)
    fill!(ΔΛ, 0.0)
    if ΔΛ_val !== nothing && ΔΛ_exp !== nothing
        fill!(ΔΛ_val, 0.0)
        fill!(ΔΛ_exp, 0)
    end
    u = _dest_to_int(u_start)
    hop = 1
    nD = length(l1.classes)
    B = l1.B
    sh = l1.shedding
    while u != 0
        if closed_noninf_scc !== nothing && !isempty(@inbounds(closed_noninf_scc[u]))
            for s_cyc in @inbounds(closed_noninf_scc[u])
                @inbounds raw_sev[s_cyc] = Inf
                @inbounds eff_sev[s_cyc] = Inf
            end
            break
        elseif closed_noninf_scc === nothing && can_reach_inf_or_abs !== nothing && !@inbounds(can_reach_inf_or_abs[u])
            break
        end
        spec = @inbounds auto_exits[u]
        (spec === nothing || spec.policy === :absorbing) && break
        if hop == 1 && first_hop !== nothing
            τ = first_hop[1]::Float64
            u_next = _dest_to_int(first_hop[2])
        else
            τ, u_next, _ = _sample_autonomous_hop_int(noise, spec, entity_id, hop)
        end
        d_inf = @inbounds inf_dists[u]
        ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, entity_id, u, 1)
        @inbounds raw_sev[u] += τ
        eff_val = (ι == 0.0 || τ == 0.0) ? 0.0 : (ι * τ)
        @inbounds eff_sev[u] += eff_val
        c_col = @inbounds inf_pos[u]
        if c_col > 0 && ι > 0.0 && τ > 0.0 && B_scale > 0.0
            @inbounds for b in 1:nD
                B_bc = B[b, c_col]
                if B_bc > 0.0
                    ΔΛ[b] += _fs_safe_prod4(B_bc, B_scale, ι, τ)
                    if ΔΛ_val !== nothing && ΔΛ_exp !== nothing
                        _fs_add_prod4!(ΔΛ_val, ΔΛ_exp, b, B_bc, B_scale, ι, τ)
                    end
                end
            end
        end
        if sh !== nothing && ι > 0.0 && τ > 0.0
            u_loc = auto_pos === nothing ? something(findfirst(==(u), l1.autonomous), 0) : @inbounds auto_pos[u]
            if u_loc > 0
                for (w_loc, w_sp) in enumerate(sh.shed_species)
                    ρ = sh.shed_rates[u_loc, w_loc]
                    ρ > 0.0 || continue
                    λ_shed = _fs_safe_prod3(ρ, ι, τ)
                    c_w = sh.clearance_rates[w_loc]
                    inv_c = 1.0 / c_w
                    L_tot = if λ_shed > 0.0
                        if isfinite(λ_shed) && λ_shed < 1e15
                            k_quanta = round(Int, draw_from_dist(noise, LANE_DWELL, Poisson(λ_shed),
                                                                 entity_id, 5000 + w_loc, hop))
                            if k_quanta > 0
                                isfinite(inv_c) ?
                                    draw_from_dist(noise, LANE_DWELL, Gamma(Float64(k_quanta), inv_c),
                                                   entity_id, 6000 + w_loc, hop) :
                                    exp(log(draw_from_dist(noise, LANE_DWELL, Gamma(Float64(k_quanta), 1.0),
                                                           entity_id, 6000 + w_loc, hop)) - log(c_w))
                            else
                                0.0
                            end
                        elseif isfinite(λ_shed) && isfinite(inv_c)
                            draw_from_dist(noise, LANE_DWELL, Gamma(λ_shed, inv_c),
                                           entity_id, 6000 + w_loc, hop)
                        else
                            exp(log(ρ) + log(ι) + log(τ) - log(c_w))
                        end
                    else
                        0.0
                    end
                    if L_tot > 0.0
                        @inbounds raw_sev[w_sp] += L_tot
                        @inbounds eff_sev[w_sp] += L_tot
                        w_col = @inbounds inf_pos[w_sp]
                        if w_col > 0 && B_scale > 0.0
                            scaled_L = B_scale * L_tot
                            @inbounds for b in 1:nD
                                B_bw = B[b, w_col]
                                if B_bw > 0.0
                                    ΔΛ[b] += B_bw * scaled_L
                                    if ΔΛ_val !== nothing && ΔΛ_exp !== nothing
                                        _fs_add_prod4!(ΔΛ_val, ΔΛ_exp, b, B_bw, B_scale, L_tot, 1.0)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        isfinite(τ) || break
        u = u_next
        hop += 1
        hop > max_hops && error("Autonomous progression exceeded $max_hops hops (possible zero-sojourn cycle in U).")
    end
    return ΔΛ
end

# ---------------------------------------------------------------------------
# Public `final_size` API (ADR-002: separate query from trajectory `solve`)
# ---------------------------------------------------------------------------

"""
    final_size(rn::ReactionSystem, u0map, pmap;
               noise = nothing, seed = 1, replicate = 1,
               equivalence = :counts, initial_condition = :fresh,
               counter_species = Symbol[]) -> FinalSizeResult

    final_size(report::CompilationReport, u0map;
               noise = nothing, seed = 1, replicate = 1,
               initial_condition = :fresh) -> FinalSizeResult

Compute exact Level-1 stochastic epidemic final size and cumulative severities via the
time-free Sellke least-closure fixed point (`SellkeFinalSize()`).
"""
function final_size(rn::ReactionSystem, u0map, pmap;
                    noise::Union{Nothing, AbstractSellkeNoise} = nothing,
                    seed::Integer = 1,
                    replicate::Integer = 1,
                    equivalence::Symbol = :counts,
                    initial_condition = :fresh,
                    counter_species::AbstractVector{Symbol} = Symbol[],
                    allow_shed_species::Bool = false)
    report = classify(rn, pmap; equivalence = equivalence,
                      counter_species = counter_species,
                      allow_shed_species = allow_shed_species)
    return final_size(report, u0map; noise = noise, seed = seed, replicate = replicate,
                      initial_condition = initial_condition)
end

@inline function _should_skip_pruned_driven_founder(u_idx::Int, struct_driven_set::Set{Int},
                                                    spec, has_inf_or_k::Bool)::Bool
    return (u_idx in struct_driven_set) && (spec === nothing || spec.policy === :absorbing) && !has_inf_or_k
end

function _compute_can_reach_inf_or_abs(n_sp::Int, l1::Level1Data,
                                       inf_pos::Vector{Int},
                                       auto_exits::Vector{Union{Nothing, CompiledAutonomousExit}},
                                       auto_pos::Union{Nothing, Vector{Int}})::BitVector
    can_reach_inf_or_abs = falses(n_sp)
    rev_auto = [Int[] for _ in 1:n_sp]
    q_ra = Int[]
    for u_idx in l1.autonomous
        sp_u = auto_exits[u_idx]
        is_abs_u = (sp_u === nothing || sp_u.policy === :absorbing)
        is_inf_u = (inf_pos[u_idx] > 0)
        is_shed_u = false
        if l1.shedding !== nothing && auto_pos !== nothing
            ul = auto_pos[u_idx]
            if ul > 0 && any(>(0.0), @view l1.shedding.shed_rates[ul, :])
                is_shed_u = true
            end
        end
        if is_abs_u || is_inf_u || is_shed_u
            can_reach_inf_or_abs[u_idx] = true
            push!(q_ra, u_idx)
        end
        if sp_u !== nothing
            for dests_v in (sp_u.dest_idxs, sp_u.branch_dest_idxs, sp_u.ext_dest_idxs)
                for d_i in dests_v
                    if d_i === nothing
                        if !can_reach_inf_or_abs[u_idx]
                            can_reach_inf_or_abs[u_idx] = true
                            push!(q_ra, u_idx)
                        end
                    else
                        push!(rev_auto[d_i], u_idx)
                    end
                end
            end
        end
    end
    q_h = 1
    while q_h <= length(q_ra)
        cur = q_ra[q_h]; q_h += 1
        for prev in rev_auto[cur]
            if !can_reach_inf_or_abs[prev]
                can_reach_inf_or_abs[prev] = true
                push!(q_ra, prev)
            end
        end
    end
    return can_reach_inf_or_abs
end

function _compute_closed_noninf_scc(n_sp::Int, l1::Level1Data,
                                    auto_exits::Vector{Union{Nothing, CompiledAutonomousExit}},
                                    can_reach_inf_or_abs::BitVector)::Vector{Vector{Int}}
    closed_scc = [Int[] for _ in 1:n_sp]
    fwd = [Int[] for _ in 1:n_sp]
    rev = [Int[] for _ in 1:n_sp]
    for u_idx in l1.autonomous
        can_reach_inf_or_abs[u_idx] && continue
        sp_u = auto_exits[u_idx]
        sp_u === nothing && continue
        for dests_v in (sp_u.dest_idxs, sp_u.branch_dest_idxs, sp_u.ext_dest_idxs)
            for d_i in dests_v
                if d_i !== nothing && !can_reach_inf_or_abs[d_i]
                    push!(fwd[u_idx], d_i)
                    push!(rev[d_i], u_idx)
                end
            end
        end
    end
    for u_idx in l1.autonomous
        can_reach_inf_or_abs[u_idx] && continue
        isempty(fwd[u_idx]) && continue
        vis = falses(n_sp)
        q = Int[]
        for v in fwd[u_idx]
            if !vis[v]
                vis[v] = true
                push!(q, v)
            end
        end
        qh = 1
        while qh <= length(q)
            cur = q[qh]; qh += 1
            for nxt in fwd[cur]
                if !vis[nxt]
                    vis[nxt] = true
                    push!(q, nxt)
                end
            end
        end
        if vis[u_idx]
            # Verify q is a true closed (bottom) SCC: every reachable node in q must be able to return to u_idx
            rev_vis = falses(n_sp)
            rq = Int[u_idx]
            rev_vis[u_idx] = true
            rqh = 1
            while rqh <= length(rq)
                cur = rq[rqh]; rqh += 1
                for prev in rev[cur]
                    if vis[prev] && !rev_vis[prev]
                        rev_vis[prev] = true
                        push!(rq, prev)
                    end
                end
            end
            if all(v -> rev_vis[v], q)
                closed_scc[u_idx] = q
            end
        end
    end
    return closed_scc
end

function final_size(report::CompilationReport, u0map;
                    noise::Union{Nothing, AbstractSellkeNoise} = nothing,
                    seed::Integer = 1,
                    replicate::Integer = 1,
                    initial_condition = :fresh,
                    check_embedded_interventions::Bool = true)
    validate_initial_condition(initial_condition)
    if _has_infectivity_kernels(report.structural.adapted)
        throw(ArgumentError("`final_size` does not support age-of-infection `@infectivity` kernels; simulate with `SellkeHybrid()` or `SellkeDiscrete()`."))
    end
    if _has_susceptibility_kernels(report.structural.adapted)
        throw(ArgumentError("`final_size` does not support `@susceptibility` continuous waning immunity kernels; simulate with `SellkeWaning()`."))
    end
    meta_fs = report.structural.adapted.system_metadata
    if meta_fs !== nothing && meta_fs.flow_spec !== nothing
        throw(ArgumentError("`final_size` does not support declarative `@flow` continuous ODEs; use `SellkeHybrid()`."))
    end
    if check_embedded_interventions && meta_fs !== nothing && meta_fs.interventions !== nothing
        throw(ArgumentError("`final_size` does not support embedded `@interventions`; simulate with `SellkeHybrid()`."))
    end
    if report.level !== :final_size || report.level1 === nothing
        throw(ArgumentError("SellkeFinalSize requires a model classified at `:final_size` (L1.0–L1.7); got `:$(report.level)`. Reasons: $(join(report.reasons, "; "))"))
    end

    sc = report.structural
    adapted = sc.adapted
    l1 = report.level1
    u0 = u0map isa AbstractVector{<:Integer} ? Int.(u0map) :
         (Base.@lock _SYMBOLICS_LOCK resolve_u0(adapted, u0map))
    length(u0) == length(adapted.species) ||
        throw(ArgumentError("u0 length $(length(u0)) does not match $(length(adapted.species)) species."))
    all(>=(0), u0) || throw(ArgumentError("Initial species counts must be non-negative integers."))
    validate_initial_history(initial_condition, adapted, u0)

    tape = noise === nothing ? SellkeNoise(seed, replicate) : noise
    auto_exits = _get_cached_auto_exits_vec(report)
    sus_dists, inf_dists = _get_cached_het_dists(report)

    nD = length(l1.classes)
    n_sp = length(adapted.species)
    inf_pos = _get_cached_l1_inf_pos(report)
    auto_pos = l1.shedding === nothing ? nothing : _build_l1_auto_pos(n_sp, l1)

    raw_sev = zeros(Float64, n_sp)
    eff_sev = zeros(Float64, n_sp)
    Λ = zeros(Float64, nD)
    ΔΛ = zeros(Float64, nD)
    Λ_val = zeros(Float64, nD)
    Λ_exp = zeros(Int, nD)
    ΔΛ_val = zeros(Float64, nD)
    ΔΛ_exp = zeros(Int, nD)

    # Precompute autonomous states that can reach an infectious, shedding, or absorbing state (so closed
    # post-recovery cycles like R1 <--> R2 terminate cleanly without infinite hops!).
    can_reach_inf_or_abs = _compute_can_reach_inf_or_abs(n_sp, l1, inf_pos, auto_exits, auto_pos)
    closed_noninf_scc = _compute_closed_noninf_scc(n_sp, l1, auto_exits, can_reach_inf_or_abs)

    # 1. Accumulate pressure from initial founders in autonomous compartments (ascending species idx)
    struct_driven_set = Set(sc.driven)
    founder_seq = 0
    for u_idx in l1.autonomous
        spec_u = @inbounds auto_exits[u_idx]
        if _should_skip_pruned_driven_founder(u_idx, struct_driven_set, spec_u, inf_dists[u_idx] !== nothing)
            continue
        end
        m_u = u0[u_idx]
        for occ_idx in 1:m_u
            founder_seq += 1
            eid = pack_entity_id(0, founder_seq)
            fhop = (spec_u !== nothing && spec_u.policy !== :absorbing) ?
                   sample_initial_autonomous_hop(tape, spec_u, initial_condition,
                                                 adapted.species_names[u_idx], occ_idx, eid) :
                   nothing
            _accumulate_autonomous_case!(ΔΛ, raw_sev, eff_sev, u_idx, eid,
                                         l1, inf_pos, auto_exits, inf_dists, tape;
                                         first_hop = fhop, auto_pos = auto_pos,
                                         can_reach_inf_or_abs = can_reach_inf_or_abs,
                                         closed_noninf_scc = closed_noninf_scc,
                                         ΔΛ_val = ΔΛ_val, ΔΛ_exp = ΔΛ_exp)
            @inbounds for b in 1:nD
                Λ[b] += ΔΛ[b]
                _fs_add_scaled!(Λ_val, Λ_exp, b, ΔΛ_val[b], ΔΛ_exp[b])
            end
        end
    end

    # 2. Prepare per-class threshold streams (lazy O(Z) Rényi for homogeneous; log-sorted for heterogeneous)
    n_init = [u0[d_sp] for d_sp in l1.classes]
    noise_cls = [something(findfirst(==(d_sp), sc.driven), a) for (a, d_sp) in enumerate(l1.classes)]
    Z = zeros(Int, nD)
    is_het = [sus_dists[d_sp] !== nothing for d_sp in l1.classes]

    # Homogeneous lazy state
    Q_next = fill(Inf, nD)
    # Heterogeneous pre-sorted (log_key, e, α, agent_id) tuples (only α > 0; avoids e/α overflow to Inf)
    het_pairs = Vector{Vector{Tuple{Float64, Float64, Float64, Int}}}(undef, nD)

    for a in 1:nD
        na = n_init[a]
        nc_a = noise_cls[a]
        if na == 0
            het_pairs[a] = Tuple{Float64, Float64, Float64, Int}[]
            continue
        end
        if is_het[a]
            d_sus = sus_dists[l1.classes[a]]
            pairs = Tuple{Float64, Float64, Float64, Int}[]
            sizehint!(pairs, na)
            for ag in 1:na
                α = draw_from_dist(tape, LANE_HET_SUS, d_sus, nc_a, 0, ag)
                e = draw_exp(tape, LANE_Q_IND, nc_a, 0, ag)
                if α > 0.0
                    key = e > 0.0 ? (log(e) - log(α)) : -Inf
                    push!(pairs, (key, e, α, ag))
                end
            end
            sort!(pairs; by = first)
            het_pairs[a] = pairs
            Q_next[a] = isempty(pairs) ? Inf : (pairs[1][2] / pairs[1][3])
        else
            het_pairs[a] = Tuple{Float64, Float64, Float64, Int}[]
            e1 = draw_exp(tape, LANE_Q_ORD, nc_a, 0, 1)
            Q_next[a] = e1 / Float64(na)
        end
    end

    # Precompute label permutations under `:labelled` contract (matching SellkeIndividual!)
    label_perms = Vector{Union{Nothing, Vector{Int}}}(nothing, nD)
    if report.equivalence === :labelled
        for a in 1:nD
            if !is_het[a] && n_init[a] > 0
                label_perms[a] = draw_permutation(tape, noise_cls[a], n_init[a])
            end
        end
    end

    # 3. Least-closure fixed point loop (order-independent by Tarski monotonicity)
    min_margin = Inf
    changed = true
    while changed
        changed = false
        for a in 1:nD
            nc_a = noise_cls[a]
            if is_het[a]
                pairs_a = het_pairs[a]
                n_pos_a = length(pairs_a)
                while Z[a] < n_pos_a
                    _, e_k, α_k, ag_k = pairs_a[Z[a] + 1]
                    _fs_pressure_reaches_het(Λ_val[a], Λ_exp[a], α_k, e_k) || break
                    changed = true
                    q_k = e_k / α_k
                    if isfinite(q_k) && isfinite(Λ[a])
                        min_margin = min(min_margin, abs(Λ[a] - q_k))
                    end
                    Z[a] += 1
                    eid = pack_entity_id(nc_a, ag_k)
                    u_entry = _choose_entry_compartment(tape, @view(l1.P[a, :]), l1.autonomous, eid)
                    _accumulate_autonomous_case!(ΔΛ, raw_sev, eff_sev, u_entry, eid,
                                                 l1, inf_pos, auto_exits, inf_dists, tape;
                                                 auto_pos = auto_pos,
                                                 can_reach_inf_or_abs = can_reach_inf_or_abs,
                                                 closed_noninf_scc = closed_noninf_scc,
                                                 ΔΛ_val = ΔΛ_val, ΔΛ_exp = ΔΛ_exp)
                    @inbounds for b in 1:nD
                        Λ[b] += ΔΛ[b]
                        _fs_add_scaled!(Λ_val, Λ_exp, b, ΔΛ_val[b], ΔΛ_exp[b])
                    end
                    Q_next[a] = Z[a] < n_pos_a ? (pairs_a[Z[a] + 1][2] / pairs_a[Z[a] + 1][3]) : Inf
                end
            else
                while Z[a] < n_init[a] && isfinite(Q_next[a]) &&
                      _fs_pressure_reaches_het(Λ_val[a], Λ_exp[a], 1.0, Q_next[a])
                    changed = true
                    if isfinite(Λ[a])
                        min_margin = min(min_margin, abs(Λ[a] - Q_next[a]))
                    end
                    Z[a] += 1
                    k = Z[a]
                    eid = if label_perms[a] !== nothing
                        pack_entity_id(nc_a, (label_perms[a]::Vector{Int})[k])
                    else
                        pack_entity_id(nc_a, k)
                    end
                    u_entry = _choose_entry_compartment(tape, @view(l1.P[a, :]), l1.autonomous, eid)
                    _accumulate_autonomous_case!(ΔΛ, raw_sev, eff_sev, u_entry, eid,
                                                 l1, inf_pos, auto_exits, inf_dists, tape;
                                                 auto_pos = auto_pos,
                                                 can_reach_inf_or_abs = can_reach_inf_or_abs,
                                                 closed_noninf_scc = closed_noninf_scc,
                                                 ΔΛ_val = ΔΛ_val, ΔΛ_exp = ΔΛ_exp)
                    @inbounds for b in 1:nD
                        Λ[b] += ΔΛ[b]
                        _fs_add_scaled!(Λ_val, Λ_exp, b, ΔΛ_val[b], ΔΛ_exp[b])
                    end
                    if k < n_init[a]
                        ek = draw_exp(tape, LANE_Q_ORD, nc_a, 0, k + 1)
                        Q_next[a] = Q_next[a] + ek / Float64(n_init[a] - k)
                    else
                        Q_next[a] = Inf
                    end
                end
            end
        end
    end

    # Include margins to first uninfected threshold in each class
    for a in 1:nD
        if Z[a] < n_init[a] && isfinite(Q_next[a]) && isfinite(Λ[a])
            min_margin = min(min_margin, abs(Q_next[a] - Λ[a]))
        end
    end

    sps_names = adapted.species_names
    fs_dict = Dict{Symbol, Int}(sps_names[l1.classes[a]] => Z[a] for a in 1:nD)
    n0_dict = Dict{Symbol, Int}(sps_names[l1.classes[a]] => n_init[a] for a in 1:nD)
    sf_dict = Dict{Symbol, Int}(sps_names[l1.classes[a]] => (n_init[a] - Z[a]) for a in 1:nD)
    sev_dict = Dict{Symbol, Float64}(sps_names[u] => raw_sev[u] for u in l1.autonomous)
    esev_dict = Dict{Symbol, Float64}(sps_names[u] => eff_sev[u] for u in l1.autonomous)
    lam_dict = Dict{Symbol, Float64}(sps_names[l1.classes[a]] => Λ[a] for a in 1:nD)

    return FinalSizeResult(fs_dict, sum(Z), n0_dict, sf_dict, sev_dict, esev_dict,
                           lam_dict, min_margin, tape, report)
end

# ---------------------------------------------------------------------------
# Closed-Form Single-Type `beta_interval` & Multitype Monotone Bisection (ADR-004)
# ---------------------------------------------------------------------------

struct _ParamReadTracker <: AbstractDict{Symbol, Float64}
    data::Dict{Symbol, Float64}
    target::Symbol
    read_target::Base.RefValue{Bool}
end
Base.length(t::_ParamReadTracker) = length(t.data)
Base.iterate(t::_ParamReadTracker) = iterate(t.data)
Base.iterate(t::_ParamReadTracker, st) = iterate(t.data, st)
Base.keys(t::_ParamReadTracker) = keys(t.data)
Base.values(t::_ParamReadTracker) = values(t.data)
Base.haskey(t::_ParamReadTracker, k::Symbol) = haskey(t.data, k)
function Base.getindex(t::_ParamReadTracker, k::Symbol)
    k === t.target && (t.read_target[] = true)
    return t.data[k]
end
function Base.get(t::_ParamReadTracker, k::Symbol, default)
    k === t.target && (t.read_target[] = true)
    return get(t.data, k, default)
end
function Base.get(f::Function, t::_ParamReadTracker, k::Symbol)
    k === t.target && (t.read_target[] = true)
    return get(f, t.data, k)
end

function _extract_unit_beta_scale(rn::ReactionSystem, pmap, param::Symbol;
                                  counter_species::AbstractVector{Symbol} = Symbol[],
                                  allow_shed_species::Bool = false)
    adapted_b = adapt_reaction_system(rn)
    resolved_p = Base.@lock _SYMBOLICS_LOCK resolve_parameters(adapted_b, pmap)
    p_dict = Dict{Symbol, Float64}()
    for (i, psym) in enumerate(adapted_b.parameter_names)
        p_dict[psym] = Float64(resolved_p[adapted_b.parameters[i]])
    end
    for kv in pmap
        k = kv.first isa Symbol ? kv.first : _species_symbol(kv.first)
        p_dict[k] = Float64(kv.second)
    end
    haskey(p_dict, param) || throw(ArgumentError("Parameter `:$param` not found in parameter map."))

    meta = get_sellke_metadata(rn)
    pb_lo, pb_hi = 0.0, Inf
    if meta !== nothing && haskey(meta.param_bounds, param)
        pb_lo, pb_hi = meta.param_bounds[param]
    end
    p_base_val = p_dict[param]
    p_probe_a = (isfinite(p_base_val) && p_base_val > 0.0) ? p_base_val :
                (isfinite(pb_hi) ? 0.5 * (max(0.0, pb_lo) + pb_hi) : max(1.0, pb_lo + 1.0))
    p_probe_b = if isfinite(pb_hi)
        cand = p_probe_a * 1.5
        cand <= pb_hi ? cand : (0.5 * (max(0.0, pb_lo) + p_probe_a))
    else
        p_probe_a * 2.0 + 0.37
    end
    if p_probe_b == p_probe_a
        p_probe_b = p_probe_a + 1.0
    end

    if meta !== nothing
        p_d1 = copy(p_dict); p_d1[param] = p_probe_a
        p_d2 = copy(p_dict); p_d2[param] = p_probe_b
        # Primary check: read-tracking AbstractDict (catches sneaky threshold closures like `p[:β] > 10.0` AND works with stratify/defaults).
        # Fallback on MethodError (closures strictly typed `::Dict{Symbol, Float64}`): evaluate across distinct concrete Dicts.
        @inline function _closure_depends_on_param(fn, time_dep::Bool = false)::Bool
            (fn === nothing || fn isa Number || fn isa UnivariateDistribution) && return false
            rt = Ref(false)
            tr = _ParamReadTracker(p_d1, param, rt)
            tracked_ok = try
                time_dep ? fn(tr, 0.0) : fn(tr)
                true
            catch err
                err isa MethodError ? false : true
            end
            if tracked_ok
                rt[] && return true
                return false
            end
            v1 = try
                time_dep ? fn(p_d1, 0.0) : fn(p_d1)
            catch
                return true
            end
            v2 = try
                time_dep ? fn(p_d2, 0.0) : fn(p_d2)
            catch
                return true
            end
            return !(typeof(v1) === typeof(v2) && v1 == v2)
        end
        for (k, v) in meta.reaction_specs
            if v isa PassageSpec
                if (param in v.param_syms) || _closure_depends_on_param(v.dist_fn, v.time_dependent)
                    throw(ArgumentError("beta_interval requires parameter `:$param` to scale only the infection matrix B, not dwell/branch specification `$k`."))
                end
            elseif v isa BranchSpec
                if (param in v.param_syms) ||
                   any(fn -> _closure_depends_on_param(fn, false), v.weight_fns) ||
                   any(fn -> _closure_depends_on_param(fn, false), v.dist_fns)
                    throw(ArgumentError("beta_interval requires parameter `:$param` to scale only the infection matrix B, not dwell/branch specification `$k`."))
                end
            elseif v isa ThresholdSpec
                if (param in v.param_syms) || _closure_depends_on_param(v.dist_fn, false)
                    throw(ArgumentError("beta_interval requires parameter `:$param` to scale only the infection matrix B, not driven threshold specification `$k`."))
                end
            end
        end
        for (k, v) in meta.species_specs
            if v isa SpeciesSellkeSpec
                if (param in v.param_syms) ||
                   _closure_depends_on_param(v.susceptibility, false) ||
                   _closure_depends_on_param(v.infectivity, false)
                    throw(ArgumentError("beta_interval requires parameter `:$param` to scale only the infection matrix B, not species heterogeneity `$k`."))
                end
            end
        end
    end

    # Choose 3 distinct positive probe points respecting any declared @parameters bounds
    b_lo, b_hi = 0.0, Inf
    if meta !== nothing && haskey(meta.param_bounds, param)
        bl, bh = meta.param_bounds[param]
        b_lo = max(0.0, Float64(bl))
        b_hi = Float64(bh)
    end
    b1, b2, b3 = if b_lo < 1.0 && 3.0 <= b_hi
        (1.0, 2.0, 3.0)
    else
        hi_use = isfinite(b_hi) ? b_hi : max(b_lo * 4.0, b_lo + 3.0)
        lo_use = b_lo > 0.0 ? b_lo : 0.0
        hi_use > lo_use ||
            throw(ArgumentError("beta_interval: parameter `:$param` bounds ($b_lo, $b_hi) contain no positive probe interval."))
        span = hi_use - lo_use
        (lo_use + 0.25 * span, lo_use + 0.5 * span, lo_use + 0.75 * span)
    end

    p1 = [k == param ? (k => b1) : (k => v) for (k, v) in p_dict]
    p2 = [k == param ? (k => b2) : (k => v) for (k, v) in p_dict]
    p3 = [k == param ? (k => b3) : (k => v) for (k, v) in p_dict]
    r1 = classify(rn, p1; counter_species = counter_species, allow_shed_species = allow_shed_species)
    r2 = classify(rn, p2; counter_species = counter_species, allow_shed_species = allow_shed_species)
    r3 = classify(rn, p3; counter_species = counter_species, allow_shed_species = allow_shed_species)
    (r1.level === :final_size && r2.level === :final_size && r3.level === :final_size &&
     r1.level1 !== nothing && r2.level1 !== nothing && r3.level1 !== nothing) ||
        throw(ArgumentError("beta_interval requires a `:final_size` Level-1 model."))

    # Symbolic certification of exact linear scaling in `param` (cannot be fooled by polynomial collocation)
    sc = r1.structural
    adapted = sc.adapted
    b_idx = findfirst(==(param), adapted.parameter_names)
    b_idx === nothing && throw(ArgumentError("Parameter `:$param` not found in system parameters."))
    b_sym = adapted.parameters[b_idx]
    other_pdict = Dict{Any, Any}(
        adapted.parameters[i] => r1.param_values[adapted.parameters[i]]
        for i in eachindex(adapted.parameters) if i != b_idx
    )
    driven_set_sym = Set(r1.level1.classes)
    auto_set_sym = Set(r1.level1.autonomous)
    Base.@lock _SYMBOLICS_LOCK begin
        for r in eachindex(adapted.reactions)
            src = sc.reaction_sources[r]
            if src !== nothing && (src in driven_set_sym)
                # Driven infection hazard must either be identically zero (with β symbolic)
                # or factor strictly linearly as `b_sym * expr_independent_of_b`
                h_other = Symbolics.substitute(sc.per_capita_hazards[r], other_pdict)
                _is_symbolically_zero(h_other) && continue
                ok_lin, _ = _linear_factor_in(h_other, b_sym)
                ok_lin || throw(ArgumentError(
                    "Infection hazard for reaction `$(adapted.reactions[r].id)` does not scale symbolically linearly with parameter `:$param` (got `$h_other`)."
                ))
            elseif src !== nothing && (src in auto_set_sym)
                # Autonomous progression & clearance rates must be symbolically independent of `b_sym`
                h_other = Symbolics.substitute(sc.per_capita_hazards[r], other_pdict)
                _is_symbolically_zero(h_other) && continue
                if _depends_on_var(h_other, b_sym)
                    throw(ArgumentError(
                        "Autonomous exit rate for reaction `$(adapted.reactions[r].id)` must be independent of scaling parameter `:$param`."
                    ))
                end
            else
                # Entry / shedding reactions must be symbolically independent of `b_sym`
                p_other = Symbolics.substitute(adapted.reactions[r].propensity_expr, other_pdict)
                _is_symbolically_zero(p_other) && continue
                if _depends_on_var(p_other, b_sym)
                    throw(ArgumentError(
                        "Environmental shedding/entry rate for reaction `$(adapted.reactions[r].id)` must be independent of scaling parameter `:$param`."
                    ))
                end
            end
        end
    end

    l1, l2, l3 = r1.level1, r2.level1, r3.level1
    s2 = b2 / b1
    s3 = b3 / b1
    if size(l1.B) != size(l2.B) || size(l1.B) != size(l3.B) ||
       !isapprox(l2.B, s2 .* l1.B; rtol = 1e-11, atol = 1e-13) ||
       !isapprox(l3.B, s3 .* l1.B; rtol = 1e-11, atol = 1e-13)
        throw(ArgumentError("Infection matrix B does not scale linearly with parameter `:$param`."))
    end
    if size(l1.P) != size(l2.P) || !isapprox(l1.P, l2.P; rtol = 1e-11, atol = 1e-13) ||
       size(l1.rates) != size(l2.rates) || !isapprox(l1.rates, l2.rates; rtol = 1e-11, atol = 1e-13) ||
       !isapprox(l1.P, l3.P; rtol = 1e-11, atol = 1e-13) ||
       !isapprox(l1.rates, l3.rates; rtol = 1e-11, atol = 1e-13)
        throw(ArgumentError("Routing matrix P and autonomous progression rates must be independent of scaling parameter `:$param`."))
    end
    if (l1.shedding === nothing) != (l2.shedding === nothing) ||
       (l1.shedding === nothing) != (l3.shedding === nothing) ||
       (l1.shedding !== nothing && (!isapprox(l1.shedding.shed_rates, l2.shedding.shed_rates; rtol = 1e-11, atol = 1e-13) ||
                                    !isapprox(l1.shedding.clearance_rates, l2.shedding.clearance_rates; rtol = 1e-11, atol = 1e-13) ||
                                    !isapprox(l1.shedding.shed_rates, l3.shedding.shed_rates; rtol = 1e-11, atol = 1e-13) ||
                                    !isapprox(l1.shedding.clearance_rates, l3.shedding.clearance_rates; rtol = 1e-11, atol = 1e-13)))
        throw(ArgumentError("Environmental shedding/clearance rates must be independent of scaling parameter `:$param`."))
    end
    # Also verify compiled autonomous dwell/branch specs and heterogeneity distributions are invariant in `param`
    # (catches programmatic `with_sellke` closures with `param_syms = Symbol[]` whose mean is invariant in `param`).
    ae1 = _get_cached_auto_exits_vec(r1)
    ae2 = _get_cached_auto_exits_vec(r2)
    ae3 = _get_cached_auto_exits_vec(r3)
    if length(ae1) != length(ae2) || length(ae1) != length(ae3) ||
       any(i -> !_auto_specs_equal(ae1[i], ae2[i]) || !_auto_specs_equal(ae1[i], ae3[i]), eachindex(ae1))
        throw(ArgumentError("beta_interval requires parameter `:$param` to scale only the infection matrix B, not autonomous dwell/branch distributions."))
    end
    sus1, inf1 = _get_cached_het_dists(r1)
    sus2, inf2 = _get_cached_het_dists(r2)
    sus3, inf3 = _get_cached_het_dists(r3)
    if sus1 != sus2 || sus1 != sus3 || inf1 != inf2 || inf1 != inf3
        throw(ArgumentError("beta_interval requires parameter `:$param` to scale only the infection matrix B, not species heterogeneity distributions."))
    end
    if _compile_driven_thresholds(r1) != _compile_driven_thresholds(r2) ||
       _compile_driven_thresholds(r1) != _compile_driven_thresholds(r3)
        throw(ArgumentError("beta_interval requires parameter `:$param` to scale only the infection matrix B, not driven threshold distributions."))
    end
    if b1 != 1.0
        l1_unit = Level1Data(l1.classes, l1.infectious, l1.autonomous, l1.B ./ b1, l1.P, l1.rates, l1.shedding)
        return CompilationReport(r1.structural, r1.level, r1.classic, r1.equivalence, r1.proof_status,
                                 r1.pruned_reactions, r1.active_reactions, r1.param_values,
                                 l1_unit, r1.reasons, r1.warnings;
                                 allow_shed_species = r1.allow_shed_species)
    end
    return r1
end

"""
    beta_interval(rn::ReactionSystem, u0map, pmap, z_obs::Int, noise::AbstractSellkeNoise;
                  param::Symbol = :β, initial_condition = :fresh,
                  counter_species = Symbol[], allow_shed_species = false,
                  tol::Float64 = 1e-12, max_beta::Float64 = 1e6) -> BetaInterval

Compute the exact parameter interval `[lo, hi)` such that `Z(β; noise) == z_obs`
(ADR-004):

- **Single-type (`|D| == 1`):** Closed-form exact formula
  `L_z = max_{0 <= k < z} Q_{(k+1)} / S_k`, `U_z = Q_{(z+1)} / S_z` (`∞` if `z == n`).
- **Multitype (`|D| > 1`):** Monotone bisection on scalar multiplier `param` scaling `B`.
"""
function beta_interval(rn::ReactionSystem, u0map, pmap, z_obs::Int, noise::AbstractSellkeNoise;
                       param::Symbol = :β,
                       initial_condition = :fresh,
                       counter_species::AbstractVector{Symbol} = Symbol[],
                       allow_shed_species::Bool = false,
                       tol::Float64 = 1e-12,
                       max_beta::Float64 = 1e6)
    (isfinite(tol) && tol >= 0.0) ||
        throw(ArgumentError("beta_interval requires finite tol >= 0; got $tol."))
    (!isnan(max_beta) && max_beta > 0.0) ||
        throw(ArgumentError("beta_interval requires max_beta > 0; got $max_beta."))
    validate_initial_condition(initial_condition)
    r1 = _extract_unit_beta_scale(rn, pmap, param;
                                  counter_species = counter_species,
                                  allow_shed_species = allow_shed_species)
    return beta_interval(r1, u0map, z_obs, noise;
                         initial_condition = initial_condition,
                         tol = tol, max_beta = max_beta)
end

"""
    beta_interval(unit_beta_report::CompilationReport, u0map, z_obs::Int, noise::AbstractSellkeNoise;
                  initial_condition = :fresh, tol = 1e-12, max_beta = 1e6) -> BetaInterval

Fast path when `unit_beta_report` is already classified with `param => 1.0`.
"""
function beta_interval(unit_report::CompilationReport, u0map, z_obs::Int, noise::AbstractSellkeNoise;
                       initial_condition = :fresh,
                       tol::Float64 = 1e-12, max_beta::Float64 = 1e6)
    (isfinite(tol) && tol >= 0.0) ||
        throw(ArgumentError("beta_interval requires finite tol >= 0; got $tol."))
    (!isnan(max_beta) && max_beta > 0.0) ||
        throw(ArgumentError("beta_interval requires max_beta > 0; got $max_beta."))
    validate_initial_condition(initial_condition)
    (unit_report.level === :final_size && unit_report.level1 !== nothing) ||
        throw(ArgumentError("beta_interval requires a Level-1 `:final_size` CompilationReport."))

    sc = unit_report.structural
    adapted = sc.adapted
    meta_bi = adapted.system_metadata
    if meta_bi !== nothing && meta_bi.interventions !== nothing
        throw(ArgumentError("`beta_interval` does not support embedded `@interventions`; simulate with `SellkeHybrid()`."))
    end
    l1 = unit_report.level1
    u0 = u0map isa AbstractVector{<:Integer} ? Int.(u0map) :
         (Base.@lock _SYMBOLICS_LOCK resolve_u0(adapted, u0map))
    length(u0) == length(adapted.species) ||
        throw(ArgumentError("u0 length $(length(u0)) does not match $(length(adapted.species)) species."))
    all(>=(0), u0) || throw(ArgumentError("Initial species counts must be non-negative integers."))
    validate_initial_history(initial_condition, adapted, u0)

    nD = length(l1.classes)
    n_total = sum(u0[d_sp] for d_sp in l1.classes)
    (0 <= z_obs <= n_total) ||
        throw(ArgumentError("Observed final size z_obs=$z_obs must satisfy 0 <= z_obs <= $n_total."))

    auto_exits = _get_cached_auto_exits_vec(unit_report)
    sus_dists, inf_dists = _get_cached_het_dists(unit_report)
    inf_pos = _get_cached_l1_inf_pos(unit_report)
    n_sp = length(adapted.species)
    auto_pos = l1.shedding === nothing ? nothing : _build_l1_auto_pos(n_sp, l1)
    can_reach_inf_or_abs = _compute_can_reach_inf_or_abs(n_sp, l1, inf_pos, auto_exits, auto_pos)
    struct_driven_set = Set(unit_report.structural.driven)
    noise_cls_vec = Int[something(findfirst(==(d_sp), unit_report.structural.driven), a) for (a, d_sp) in enumerate(l1.classes)]

    if nD == 1
        n = u0[l1.classes[1]]
        nc1 = noise_cls_vec[1]
        raw_sev = zeros(Float64, n_sp)
        eff_sev = zeros(Float64, n_sp)
        ΔS = zeros(Float64, 1)
        ΔS_val = zeros(Float64, 1)
        ΔS_exp = zeros(Int, 1)

        S_val = 0.0
        S_exp = 0
        founder_seq = 0
        for u_idx in l1.autonomous
            spec_u = @inbounds auto_exits[u_idx]
            if _should_skip_pruned_driven_founder(u_idx, struct_driven_set, spec_u, inf_dists[u_idx] !== nothing)
                continue
            end
            for occ_idx in 1:u0[u_idx]
                founder_seq += 1
                eid = pack_entity_id(0, founder_seq)
                fhop = (spec_u !== nothing && spec_u.policy !== :absorbing) ?
                       sample_initial_autonomous_hop(noise, spec_u, initial_condition,
                                                     adapted.species_names[u_idx], occ_idx, eid) :
                       nothing
                _accumulate_autonomous_case!(ΔS, raw_sev, eff_sev, u_idx, eid,
                                             l1, inf_pos, auto_exits, inf_dists, noise;
                                             first_hop = fhop, auto_pos = auto_pos,
                                             can_reach_inf_or_abs = can_reach_inf_or_abs,
                                             ΔΛ_val = ΔS_val, ΔΛ_exp = ΔS_exp)
                if ΔS_val[1] > 0.0
                    S_val, S_exp = isinf(ΔS_val[1]) ? (Inf, 0) :
                        (isinf(S_val) ? (Inf, 0) : _lr_me_add(S_val, S_exp, ΔS_val[1], ΔS_exp[1]))
                end
            end
        end

        is_het = sus_dists[l1.classes[1]] !== nothing
        # R24-M26: Store (log_key, e, α, ag) so e/α overflow never collapses distinct positive susceptibilities
        het_pairs = Tuple{Float64, Float64, Float64, Int}[]
        if is_het && n > 0
            d_sus = sus_dists[l1.classes[1]]
            resize!(het_pairs, n)
            for ag in 1:n
                α = draw_from_dist(noise, LANE_HET_SUS, d_sus, nc1, 0, ag)
                e = draw_exp(noise, LANE_Q_IND, nc1, 0, ag)
                lkey = α > 0.0 ? (e > 0.0 ? (log(e) - log(α)) : -Inf) : Inf
                het_pairs[ag] = (lkey, e, α, ag)
            end
            sort!(het_pairs; by = first)
        end

        q_prev_ref = Ref(0.0)
        @inline function _next_q_pair(k::Int)::Tuple{Float64, Float64}
            if is_het
                p = @inbounds het_pairs[k]
                return (p[2], p[3])
            else
                ek = draw_exp(noise, LANE_Q_ORD, nc1, 0, k)
                qv = q_prev_ref[] + ek / Float64(n - k + 1)
                q_prev_ref[] = qv
                return (qv, 1.0)
            end
        end
        @inline function _ratio_over_S(e_k::Float64, α_k::Float64, sv::Float64, se::Int)::Float64
            (α_k <= 0.0 || isinf(e_k)) && return Inf
            e_k <= 0.0 && return 0.0
            isinf(sv) && return 0.0
            sv <= 0.0 && return Inf
            me, ee = frexp(e_k); mα, eα = frexp(α_k); ms, es = frexp(sv)
            return ldexp(me / (mα * ms), ee - eα - (se + es))
        end

        if z_obs == 0
            if n == 0 || S_val == 0.0
                return BetaInterval(0.0, Inf, true, 0, noise)
            end
            e1, α1 = _next_q_pair(1)
            hi = _ratio_over_S(e1, α1, S_val, S_exp)
            return BetaInterval(0.0, hi, 0.0 < hi, 0, noise)
        end

        if S_val == 0.0
            return BetaInterval(Inf, 0.0, false, z_obs, noise)
        end

        label_perm1 = (unit_report.equivalence === :labelled && !is_het && n > 0) ?
                      draw_permutation(noise, nc1, n) : nothing

        lo = 0.0
        for k in 1:z_obs
            ek, αk = _next_q_pair(k)
            lo = max(lo, _ratio_over_S(ek, αk, S_val, S_exp))
            eid = if is_het
                pack_entity_id(nc1, het_pairs[k][4])
            elseif label_perm1 !== nothing
                pack_entity_id(nc1, label_perm1[k])
            else
                pack_entity_id(nc1, k)
            end
            u_entry = _choose_entry_compartment(noise, @view(l1.P[1, :]), l1.autonomous, eid)
            _accumulate_autonomous_case!(ΔS, raw_sev, eff_sev, u_entry, eid,
                                         l1, inf_pos, auto_exits, inf_dists, noise;
                                         auto_pos = auto_pos,
                                         can_reach_inf_or_abs = can_reach_inf_or_abs,
                                         ΔΛ_val = ΔS_val, ΔΛ_exp = ΔS_exp)
            if ΔS_val[1] > 0.0
                S_val, S_exp = isinf(ΔS_val[1]) ? (Inf, 0) :
                    (isinf(S_val) ? (Inf, 0) : _lr_me_add(S_val, S_exp, ΔS_val[1], ΔS_exp[1]))
            end
        end

        hi = if z_obs == n
            Inf
        else
            en, αn = _next_q_pair(z_obs + 1)
            _ratio_over_S(en, αn, S_val, S_exp)
        end

        return BetaInterval(lo, hi, lo < hi, z_obs, noise)
    else
        # Multitype: hoist founder pressure & sorted heterogeneous thresholds ONCE per tape!
        raw_sev_0 = zeros(Float64, n_sp)
        eff_sev_0 = zeros(Float64, n_sp)
        Λ_founder_v = zeros(Float64, nD)
        Λ_founder_e = zeros(Int, nD)
        ΔΛ_tmp = zeros(Float64, nD)
        ΔΛ_tmp_v = zeros(Float64, nD)
        ΔΛ_tmp_e = zeros(Int, nD)

        founder_seq = 0
        for u_idx in l1.autonomous
            spec_u = @inbounds auto_exits[u_idx]
            if _should_skip_pruned_driven_founder(u_idx, struct_driven_set, spec_u, inf_dists[u_idx] !== nothing)
                continue
            end
            for occ_idx in 1:u0[u_idx]
                founder_seq += 1
                eid = pack_entity_id(0, founder_seq)
                fhop = (spec_u !== nothing && spec_u.policy !== :absorbing) ?
                       sample_initial_autonomous_hop(noise, spec_u, initial_condition,
                                                     adapted.species_names[u_idx], occ_idx, eid) :
                       nothing
                _accumulate_autonomous_case!(ΔΛ_tmp, raw_sev_0, eff_sev_0, u_idx, eid,
                                             l1, inf_pos, auto_exits, inf_dists, noise;
                                             first_hop = fhop, auto_pos = auto_pos,
                                             can_reach_inf_or_abs = can_reach_inf_or_abs,
                                             ΔΛ_val = ΔΛ_tmp_v, ΔΛ_exp = ΔΛ_tmp_e)
                @inbounds for b in 1:nD
                    dbv = ΔΛ_tmp_v[b]
                    if dbv > 0.0
                        Λ_founder_v[b], Λ_founder_e[b] = isinf(dbv) || isinf(Λ_founder_v[b]) ? (Inf, 0) :
                            _lr_me_add(Λ_founder_v[b], Λ_founder_e[b], dbv, ΔΛ_tmp_e[b])
                    end
                end
            end
        end

        n_init = [u0[d_sp] for d_sp in l1.classes]
        is_het = [sus_dists[d_sp] !== nothing for d_sp in l1.classes]
        het_pairs = Vector{Vector{Tuple{Float64, Float64, Float64, Int}}}(undef, nD)
        for a in 1:nD
            na = n_init[a]
            nca = noise_cls_vec[a]
            if is_het[a]
                d_sus = sus_dists[l1.classes[a]]
                pairs = Vector{Tuple{Float64, Float64, Float64, Int}}(undef, na)
                for ag in 1:na
                    α = draw_from_dist(noise, LANE_HET_SUS, d_sus, nca, 0, ag)
                    e = draw_exp(noise, LANE_Q_IND, nca, 0, ag)
                    lkey = α > 0.0 ? (e > 0.0 ? (log(e) - log(α)) : -Inf) : Inf
                    pairs[ag] = (lkey, e, α, ag)
                end
                sort!(pairs; by = first)
                het_pairs[a] = pairs
            else
                het_pairs[a] = Tuple{Float64, Float64, Float64, Int}[]
            end
        end

        Λ_buf_v = Vector{Float64}(undef, nD)
        Λ_buf_e = Vector{Int}(undef, nD)
        Z_buf = Vector{Int}(undef, nD)
        E_next_buf = Vector{Float64}(undef, nD)
        A_next_buf = Vector{Float64}(undef, nD)
        raw_scratch = Vector{Float64}(undef, n_sp)
        eff_scratch = Vector{Float64}(undef, n_sp)

        # Lazily cache per-case thresholds Q[a][k] and unit-scale pressure increments ΔΛ[a][k]
        # across all bisection probes (eliminates redundant Philox/quantile/hop work — 50-200x faster!)
        cached_Q = [Float64[] for _ in 1:nD]
        cached_ΔΛ = [Vector{Tuple{Vector{Float64}, Vector{Int}}}() for _ in 1:nD]

        @inline function _get_ea(a::Int, k::Int)::Tuple{Float64, Float64}
            if is_het[a]
                p = @inbounds het_pairs[a][k]
                return (p[2], p[3])
            end
            nca = @inbounds noise_cls_vec[a]
            qs = @inbounds cached_Q[a]
            while length(qs) < k
                j = length(qs) + 1
                prev_q = j == 1 ? 0.0 : @inbounds qs[j - 1]
                ek = draw_exp(noise, LANE_Q_ORD, nca, 0, j)
                push!(qs, prev_q + ek / Float64(n_init[a] - j + 1))
            end
            return (@inbounds(qs[k]), 1.0)
        end

        label_perms = Vector{Union{Nothing, Vector{Int}}}(nothing, nD)
        if unit_report.equivalence === :labelled
            for a in 1:nD
                if !is_het[a] && n_init[a] > 0
                    label_perms[a] = draw_permutation(noise, noise_cls_vec[a], n_init[a])
                end
            end
        end

        @inline function _get_dlam(a::Int, k::Int)::Tuple{Vector{Float64}, Vector{Int}}
            nca = @inbounds noise_cls_vec[a]
            ds = @inbounds cached_ΔΛ[a]
            while length(ds) < k
                j = length(ds) + 1
                eid = if is_het[a]
                    pack_entity_id(nca, het_pairs[a][j][4])
                elseif label_perms[a] !== nothing
                    pack_entity_id(nca, (label_perms[a]::Vector{Int})[j])
                else
                    pack_entity_id(nca, j)
                end
                u_entry = _choose_entry_compartment(noise, @view(l1.P[a, :]), l1.autonomous, eid)
                _accumulate_autonomous_case!(ΔΛ_tmp, raw_scratch, eff_scratch, u_entry, eid,
                                             l1, inf_pos, auto_exits, inf_dists, noise;
                                             auto_pos = auto_pos, B_scale = 1.0,
                                             can_reach_inf_or_abs = can_reach_inf_or_abs,
                                             ΔΛ_val = ΔΛ_tmp_v, ΔΛ_exp = ΔΛ_tmp_e)
                push!(ds, (copy(ΔΛ_tmp_v), copy(ΔΛ_tmp_e)))
            end
            return @inbounds ds[k]
        end

        function z_of_c(c::Float64)::Int
            @inbounds for b in 1:nD
                if c > 0.0 && Λ_founder_v[b] > 0.0
                    if isinf(c) || isinf(Λ_founder_v[b])
                        Λ_buf_v[b] = Inf; Λ_buf_e[b] = 0
                    else
                        Λ_buf_v[b], Λ_buf_e[b] = _lr_me_mul(c, 0, Λ_founder_v[b], Λ_founder_e[b])
                    end
                else
                    Λ_buf_v[b] = 0.0; Λ_buf_e[b] = 0
                end
                Z_buf[b] = 0
                if n_init[b] > 0
                    eb, αb = _get_ea(b, 1)
                    E_next_buf[b] = eb; A_next_buf[b] = αb
                else
                    E_next_buf[b] = Inf; A_next_buf[b] = 0.0
                end
            end
            changed = true
            while changed
                changed = false
                for a in 1:nD
                    while Z_buf[a] < n_init[a] && A_next_buf[a] > 0.0 && isfinite(E_next_buf[a]) &&
                          (isinf(Λ_buf_v[a]) || begin
                              pv, pe = _lr_me_mul(A_next_buf[a], 0, Λ_buf_v[a], Λ_buf_e[a])
                              _lr_me_ge_f64(pv, pe, E_next_buf[a])
                          end)
                        changed = true
                        Z_buf[a] += 1
                        k = Z_buf[a]
                        dlam_v, dlam_e = _get_dlam(a, k)
                        @inbounds for b in 1:nD
                            dbv = dlam_v[b]
                            if dbv > 0.0 && c > 0.0
                                if isinf(c) || isinf(dbv) || isinf(Λ_buf_v[b])
                                    Λ_buf_v[b] = Inf; Λ_buf_e[b] = 0
                                else
                                    dv, de = _lr_me_mul(c, 0, dbv, dlam_e[b])
                                    Λ_buf_v[b], Λ_buf_e[b] = _lr_me_add(Λ_buf_v[b], Λ_buf_e[b], dv, de)
                                end
                            end
                        end
                        if k < n_init[a]
                            ea, αa = _get_ea(a, k + 1)
                            E_next_buf[a] = ea; A_next_buf[a] = αa
                        else
                            E_next_buf[a] = Inf; A_next_buf[a] = 0.0
                        end
                    end
                end
            end
            return sum(Z_buf)
        end

        function _bisect_beta_crossing(a_init::Float64, b_init::Float64, pred::Function)::Float64
            a_b, b_b = a_init, b_init
            pred(a_b) && return a_b
            # Exponent bracketing handles arbitrarily small or wide crossing brackets in <= 12 evaluations
            if a_b == 0.0 && b_b > 0.0
                c_min = nextfloat(0.0)
                if pred(c_min)
                    return c_min
                end
                e_lo = -1074
                e_hi = exponent(b_b)
                if e_hi > e_lo + 1
                    while e_hi - e_lo > 1
                        e_mid = (e_lo + e_hi) >> 1
                        c_mid = ldexp(1.0, e_mid)
                        if pred(c_mid)
                            e_hi = e_mid
                            b_b = c_mid
                        else
                            e_lo = e_mid
                            a_b = c_mid
                        end
                    end
                    a_b = max(a_b, ldexp(1.0, e_lo))
                end
            elseif a_b > 0.0 && b_b > 4.0 * a_b
                e_lo = exponent(a_b)
                e_hi = exponent(b_b)
                while e_hi - e_lo > 1
                    e_mid = (e_lo + e_hi) >> 1
                    c_mid = ldexp(1.0, e_mid)
                    if c_mid <= a_b
                        e_lo = e_mid
                    elseif c_mid >= b_b
                        e_hi = e_mid
                    elseif pred(c_mid)
                        e_hi = e_mid
                        b_b = c_mid
                    else
                        e_lo = e_mid
                        a_b = c_mid
                    end
                end
            end
            for _ in 1:120
                (b_b - a_b <= tol * b_b) && break
                mid = a_b + 0.5 * (b_b - a_b)
                (mid == a_b || mid == b_b) && break
                if pred(mid)
                    b_b = mid
                else
                    a_b = mid
                end
            end
            return b_b
        end

        lo = if z_obs == 0
            0.0
        else
            if all(==(0.0), Λ_founder_v)
                return BetaInterval(Inf, 0.0, false, z_obs, noise)
            end
            hi_search = min(1.0, max_beta)
            while hi_search < max_beta && z_of_c(hi_search) < z_obs
                hi_search = min(max_beta, hi_search * 2.0)
            end
            if z_of_c(hi_search) < z_obs
                if z_of_c(Inf) < z_obs
                    return BetaInterval(Inf, 0.0, false, z_obs, noise)
                end
                # Finite crossing exists above max_beta: keep expanding up to floatmax(Float64)
                fmax = floatmax(Float64)
                while hi_search < fmax && z_of_c(hi_search) < z_obs
                    hi_search = hi_search >= 0.5 * fmax ? fmax : (hi_search * 2.0)
                end
                if z_of_c(hi_search) < z_obs
                    return BetaInterval(Inf, 0.0, false, z_obs, noise)
                end
            end
            _bisect_beta_crossing(0.0, hi_search, c -> z_of_c(c) >= z_obs)
        end

        hi = if z_obs == n_total
            Inf
        else
            hi_search = max(1.0, lo >= 0.5 * floatmax(Float64) ? floatmax(Float64) : (lo * 2.0))
            if isfinite(max_beta)
                hi_search = min(max_beta, hi_search)
            end
            while hi_search < max_beta && z_of_c(hi_search) <= z_obs
                hi_search = min(max_beta, hi_search >= 0.5 * floatmax(Float64) ? floatmax(Float64) : (hi_search * 2.0))
            end
            if z_of_c(hi_search) <= z_obs
                # Check if even c = Inf cannot exceed z_obs (e.g. immune α=0 or unreachable susceptible class)
                if z_of_c(Inf) <= z_obs
                    Inf
                else
                    # Finite upper bound exists above max_beta: expand up to floatmax(Float64)
                    fmax = floatmax(Float64)
                    while hi_search < fmax && z_of_c(hi_search) <= z_obs
                        hi_search = hi_search >= 0.5 * fmax ? fmax : (hi_search * 2.0)
                    end
                    if z_of_c(hi_search) <= z_obs
                        Inf
                    else
                        _bisect_beta_crossing(lo, hi_search, c -> z_of_c(c) > z_obs)
                    end
                end
            else
                _bisect_beta_crossing(lo, hi_search, c -> z_of_c(c) > z_obs)
            end
        end

        mid_probe = isfinite(hi) ? (lo + 0.5 * (hi - lo)) : (lo >= 0.5 * floatmax(Float64) ? floatmax(Float64) : max(lo + 1.0, 2.0 * lo))
        nonempty = (lo < hi) && (z_of_c(mid_probe) == z_obs || z_of_c(lo) == z_obs)
        return BetaInterval(lo, hi, nonempty, z_obs, noise)
    end
end

function _prior_interval_mass_and_sample(prior::UnivariateDistribution, lo::Float64, hi::Float64,
                                         u::Float64)
    if prior isa Dirac
        v = Float64(prior.value)
        return (lo <= v && v < hi) ? (1.0, v) : (0.0, NaN)
    elseif prior isa Distributions.DiscreteNonParametric
        xs = Distributions.support(prior)
        ps = Distributions.probs(prior)
        w = 0.0
        @inbounds for i in eachindex(xs)
            xi = Float64(xs[i])
            if lo <= xi && xi < hi
                w += Float64(ps[i])
            end
        end
        w <= 0.0 && return (0.0, NaN)
        thresh = u * w
        acc = 0.0
        last_x = NaN
        @inbounds for i in eachindex(xs)
            xi = Float64(xs[i])
            if lo <= xi && xi < hi
                pi = Float64(ps[i])
                if pi > 0.0
                    last_x = xi
                    acc += pi
                    if acc >= thresh
                        return (w, xi)
                    end
                end
            end
        end
        return (w, last_x)
    elseif prior isa Distributions.MixtureModel
        ps = Distributions.probs(prior)
        cs = Distributions.components(prior)
        ws = Vector{Float64}(undef, length(cs))
        w_tot = 0.0
        for i in eachindex(cs)
            pi = Float64(ps[i])
            if pi > 0.0
                wi, _ = _prior_interval_mass_and_sample(cs[i], lo, hi, u)
                ws[i] = pi * wi
                w_tot += ws[i]
            else
                ws[i] = 0.0
            end
        end
        w_tot > 0.0 || return (0.0, NaN)
        max_ws = maximum(ws)
        max_ws > 0.0 || return (0.0, NaN)
        w_tot_s = 0.0
        @inbounds for i in eachindex(ws)
            ws[i] > 0.0 && (w_tot_s += ws[i] / max_ws)
        end
        target_s = u * w_tot_s
        acc_s = 0.0
        k_pick = 0
        for i in eachindex(cs)
            ws[i] > 0.0 || continue
            wsi = ws[i] / max_ws
            if target_s <= acc_s + wsi
                k_pick = i
                break
            end
            acc_s += wsi
            k_pick = i
        end
        w_pick_s = ws[k_pick] / max_ws
        u_sub = clamp((target_s - acc_s) / w_pick_s, nextfloat(0.0), prevfloat(1.0))
        _, s_pick = _prior_interval_mass_and_sample(cs[k_pick], lo, hi, u_sub)
        return (w_tot, s_pick)
    elseif prior isa Distributions.Censored
        lo_c = _bound_lo(prior.lower)
        hi_c = _bound_hi(prior.upper)
        w_lo_at = (isfinite(lo_c) && lo <= lo_c && lo_c < hi) ?
                  first(_prior_interval_mass_and_sample(prior.uncensored, -Inf, nextfloat(lo_c), u)) : 0.0
        w_hi_at = (isfinite(hi_c) && lo <= hi_c && hi_c < hi) ?
                  (hi_c > lo_c ? _surv_inclusive_comp(prior.uncensored, hi_c) : _safe_ccdf(prior.uncensored, hi_c)) : 0.0
        int_lo = max(lo, isfinite(lo_c) ? nextfloat(lo_c) : -Inf)
        int_hi = min(hi, hi_c)
        w_int, _ = int_lo < int_hi ? _prior_interval_mass_and_sample(prior.uncensored, int_lo, int_hi, u) : (0.0, NaN)
        w_tot = w_lo_at + w_int + w_hi_at
        w_tot > 0.0 || return (0.0, NaN)
        max_w = max(w_lo_at, w_int, w_hi_at)
        w_lo_s = w_lo_at / max_w
        w_int_s = w_int / max_w
        w_hi_s = w_hi_at / max_w
        t_u = u * (w_lo_s + w_int_s + w_hi_s)
        if t_u < w_lo_s
            return (w_tot, lo_c)
        elseif w_int_s > 0.0 && t_u < w_lo_s + w_int_s
            u_int = clamp((t_u - w_lo_s) / w_int_s, nextfloat(0.0), prevfloat(1.0))
            _, s_i = _prior_interval_mass_and_sample(prior.uncensored, int_lo, int_hi, u_int)
            return (w_tot, s_i)
        else
            return (w_tot, hi_c)
        end
    elseif prior isa Distributions.Truncated
        lo_t = _bound_lo(prior.lower)
        hi_t = _bound_hi(prior.upper)
        tp = _trunc_total_mass(prior)
        eff_lo = max(lo, lo_t)
        eff_hi = isfinite(hi_t) ? min(hi, nextfloat(hi_t)) : hi
        eff_lo < eff_hi || return (0.0, NaN)
        sample_hi = isfinite(eff_hi) ? min(hi_t, prevfloat(eff_hi)) : hi_t
        sample_hi < eff_lo && (sample_hi = eff_lo)
        w_u, s_u = _prior_interval_mass_and_sample(prior.untruncated, eff_lo, eff_hi, u)
        if tp > 0.0 && w_u > 0.0
            return (clamp(w_u / tp, 0.0, 1.0), clamp(s_u, eff_lo, sample_hi))
        end
        # Exact bounded discrete log-PMF normalization restricted strictly to [eff_lo, eff_hi)
        if prior.untruncated isa DiscreteUnivariateDistribution
            ok_bd, k_lo_t, k_hi_t = _bounded_discrete_trunc_bounds(prior)
            if ok_bd
                k_lo_e = max(k_lo_t, ceil(Int, eff_lo))
                k_hi_e = if isfinite(eff_hi)
                    min(k_hi_t, isinteger(eff_hi) ? (Int(eff_hi) - 1) : floor(Int, eff_hi))
                else
                    k_hi_t
                end
                k_lo_e <= k_hi_e || return (0.0, NaN)
                lmax_t = -Inf
                for k in k_lo_t:k_hi_t
                    lp = Float64(Distributions.logpdf(prior.untruncated, k))
                    lp > lmax_t && (lmax_t = lp)
                end
                isfinite(lmax_t) || return (0.0, NaN)
                sum_tot = 0.0
                lmax_e = -Inf
                for k in k_lo_t:k_hi_t
                    lp = Float64(Distributions.logpdf(prior.untruncated, k))
                    if isfinite(lp)
                        sum_tot += exp(lp - lmax_t)
                        if k_lo_e <= k <= k_hi_e && lp > lmax_e
                            lmax_e = lp
                        end
                    end
                end
                (sum_tot > 0.0 && isfinite(lmax_e)) || return (0.0, NaN)
                sum_e_t = 0.0
                sum_e_loc = 0.0
                for k in k_lo_e:k_hi_e
                    lp = Float64(Distributions.logpdf(prior.untruncated, k))
                    if isfinite(lp)
                        sum_e_t += exp(lp - lmax_t)
                        sum_e_loc += exp(lp - lmax_e)
                    end
                end
                w_cond = clamp(sum_e_t / sum_tot, 0.0, 1.0)
                w_cond > 0.0 || return (0.0, NaN)
                target = u * sum_e_loc
                acc = 0.0
                picked = k_lo_e
                for k in k_lo_e:k_hi_e
                    lp = Float64(Distributions.logpdf(prior.untruncated, k))
                    if isfinite(lp)
                        picked = k
                        acc += exp(lp - lmax_e)
                        acc >= target && break
                    end
                end
                return (w_cond, Float64(picked))
            end
        end
        # R24-H12: Far-tail log-space conditional mass & sample (both right-tail logccdf and deep left-tail logcdf)
        lc_lo_t = isfinite(lo_t) ? _safe_logsurv_inclusive(prior.untruncated, lo_t) : 0.0
        lc_hi_t = isfinite(hi_t) ? _safe_logccdf(prior.untruncated, hi_t) : -Inf
        lc_lo_e = isfinite(eff_lo) ? _safe_logsurv_inclusive(prior.untruncated, eff_lo) : 0.0
        lc_hi_e = isfinite(eff_hi) ? _safe_logsurv_inclusive(prior.untruncated, eff_hi) : -Inf
        if isfinite(hi_t) && ((isfinite(lc_hi_t) && lc_hi_t >= lc_lo_t) || (isfinite(lc_hi_e) && lc_hi_e >= lc_lo_e))
            lf_hi_t = _safe_logcdf(prior.untruncated, hi_t)
            lf_lo_t = isfinite(lo_t) ? _safe_logcdf_strict(prior.untruncated, lo_t) : -Inf
            isfinite(lf_hi_t) || return (0.0, NaN)
            log_tp_l = (isfinite(lf_lo_t) && lf_lo_t < lf_hi_t) ? (lf_hi_t + log(-expm1(lf_lo_t - lf_hi_t))) :
                       (isfinite(lf_lo_t) ? -Inf : lf_hi_t)
            isfinite(log_tp_l) || return (0.0, NaN)
            lf_hi_e = isfinite(eff_hi) ? _safe_logcdf_strict(prior.untruncated, eff_hi) : 0.0
            lf_lo_e = isfinite(eff_lo) ? _safe_logcdf_strict(prior.untruncated, eff_lo) : -Inf
            isfinite(lf_hi_e) || return (0.0, NaN)
            log_wu_l = (isfinite(lf_lo_e) && lf_lo_e < lf_hi_e) ? (lf_hi_e + log(-expm1(lf_lo_e - lf_hi_e))) :
                       (isfinite(lf_lo_e) ? -Inf : lf_hi_e)
            isfinite(log_wu_l) || return (0.0, NaN)
            w_cond_l = clamp(exp(log_wu_l - log_tp_l), 0.0, 1.0)
            w_cond_l > 0.0 || return (0.0, NaN)
            uc = clamp(u, nextfloat(0.0), prevfloat(1.0))
            target_lf = isfinite(lf_lo_e) ? _log_add_exp_f64(lf_lo_e + log1p(-uc), lf_hi_e + log(uc)) : (lf_hi_e + log(uc))
            s_left = try Float64(Distributions.invlogcdf(prior.untruncated, target_lf)) catch; NaN end
            if !isfinite(s_left) || s_left < eff_lo || s_left > sample_hi
                bl, bh = eff_lo, sample_hi
                for _ in 1:80
                    bm = 0.5 * (bl + bh)
                    (bm == bl || bm == bh) && break
                    if _safe_logcdf(prior.untruncated, bm) < target_lf
                        bl = bm
                    else
                        bh = bm
                    end
                end
                s_left = 0.5 * (bl + bh)
            end
            return (w_cond_l, clamp(s_left, eff_lo, sample_hi))
        end
        isfinite(lc_lo_t) || return (0.0, NaN)
        log_tp = isfinite(lc_hi_t) ? (lc_hi_t >= lc_lo_t ? -Inf : lc_lo_t + log(-expm1(lc_hi_t - lc_lo_t))) : lc_lo_t
        isfinite(log_tp) || return (0.0, NaN)
        isfinite(lc_lo_e) || return (0.0, NaN)
        log_wu = isfinite(lc_hi_e) ? (lc_hi_e >= lc_lo_e ? -Inf : lc_lo_e + log(-expm1(lc_hi_e - lc_lo_e))) : lc_lo_e
        isfinite(log_wu) || return (0.0, NaN)
        w_cond = clamp(exp(log_wu - log_tp), 0.0, 1.0)
        w_cond > 0.0 || return (0.0, NaN)
        ratio = isfinite(lc_hi_e) ? exp(lc_hi_e - lc_lo_e) : 0.0
        mix = clamp((1.0 - u) + u * ratio, nextfloat(0.0), 1.0)
        s_far = _inv_logccdf_safe(prior.untruncated, lc_lo_e + log(mix))
        return (w_cond, clamp(isfinite(s_far) ? s_far : eff_lo, eff_lo, sample_hi))
    elseif prior isa Distributions.LocationScale && prior.ρ isa DiscreteUnivariateDistribution
        μ_ls = Float64(prior.μ)
        σ_ls = Float64(prior.σ)
        if σ_ls == 0.0
            return (μ_ls >= lo && μ_ls < hi) ? (1.0, μ_ls) : (0.0, NaN)
        elseif prior.ρ isa Distributions.DiscreteNonParametric
            supp = Distributions.support(prior.ρ)
            ps_np = Distributions.probs(prior.ρ)
            idx_in = Int[]
            ws_in = Float64[]
            w_tot = 0.0
            for i in eachindex(supp)
                y = μ_ls + σ_ls * Float64(supp[i])
                if y >= lo && y < hi
                    pi = Float64(ps_np[i])
                    if pi > 0.0
                        push!(idx_in, i)
                        push!(ws_in, pi)
                        w_tot += pi
                    end
                end
            end
            w_tot > 0.0 || return (0.0, NaN)
            max_w = maximum(ws_in)
            tot_s = sum(w / max_w for w in ws_in)
            t_u = u * tot_s
            acc_s = 0.0
            pick_i = idx_in[end]
            for (k_i, w) in enumerate(ws_in)
                acc_s += w / max_w
                if t_u <= acc_s
                    pick_i = idx_in[k_i]
                    break
                end
            end
            return (w_tot, μ_ls + σ_ls * Float64(supp[pick_i]))
        elseif σ_ls > 0.0
            a_raw = (lo - μ_ls) / σ_ls
            b_raw = isinf(hi) ? (hi > 0.0 ? Inf : -Inf) : (hi - μ_ls) / σ_ls
            (a_raw == Inf || b_raw == -Inf) && return (0.0, NaN)
            if _is_integer_lattice_dist(prior.ρ)
                min_s = try Float64(Distributions.minimum(prior.ρ)) catch; -Inf end
                max_s = try Float64(Distributions.maximum(prior.ρ)) catch; Inf end
                if isfinite(min_s) && (μ_ls + σ_ls * min_s >= hi)
                    return (0.0, NaN)
                end
                if isfinite(max_s) && (μ_ls + σ_ls * max_s < lo)
                    return (0.0, NaN)
                end
                k_lo = if !isfinite(a_raw)
                    min_s
                else
                    k_est = clamp(ceil(a_raw), min_s, max_s)
                    if μ_ls + σ_ls * k_est < lo
                        step_k = 1.0; k_a = k_est; k_b = min(max_s, k_a + step_k)
                        while isfinite(k_b) && k_b < max_s && (μ_ls + σ_ls * k_b < lo)
                            k_a = k_b; step_k *= 2.0; k_b = min(max_s, k_a + step_k)
                            k_b == k_a && break
                        end
                        if μ_ls + σ_ls * k_b < lo
                            Inf
                        else
                            for _ in 1:64
                                mid = floor(_safe_midpoint(k_a, k_b))
                                (mid <= k_a || mid >= k_b) && break
                                if μ_ls + σ_ls * mid < lo; k_a = mid; else; k_b = mid; end
                            end
                            k_b
                        end
                    else
                        step_k = 1.0; k_b = k_est; k_a = max(min_s, k_b - step_k)
                        while isfinite(k_a) && k_a > min_s && (μ_ls + σ_ls * k_a >= lo)
                            k_b = k_a; step_k *= 2.0; k_a = max(min_s, k_b - step_k)
                            k_a == k_b && break
                        end
                        if isfinite(k_a) && (μ_ls + σ_ls * k_a >= lo)
                            k_a
                        else
                            for _ in 1:64
                                mid = floor(_safe_midpoint(k_a, k_b))
                                (mid <= k_a || mid >= k_b) && break
                                if μ_ls + σ_ls * mid >= lo; k_b = mid; else; k_a = mid; end
                            end
                            k_b
                        end
                    end
                end
                isfinite(k_lo) || return (0.0, NaN)
                lo_s = k_lo
                if isfinite(b_raw)
                    k_est = clamp(floor(b_raw), min_s, max_s)
                    k_hi = if μ_ls + σ_ls * k_est >= hi
                        step_k = 1.0; k_b = k_est; k_a = max(min_s, k_b - step_k)
                        while isfinite(k_a) && k_a > min_s && (μ_ls + σ_ls * k_a >= hi)
                            k_b = k_a; step_k *= 2.0; k_a = max(min_s, k_b - step_k)
                            k_a == k_b && break
                        end
                        if μ_ls + σ_ls * k_a >= hi
                            -Inf
                        else
                            for _ in 1:64
                                mid = ceil(_safe_midpoint(k_a, k_b))
                                (mid <= k_a || mid >= k_b) && break
                                if μ_ls + σ_ls * mid >= hi; k_b = mid; else; k_a = mid; end
                            end
                            k_a
                        end
                    else
                        step_k = 1.0; k_a = k_est; k_b = min(max_s, k_a + step_k)
                        while isfinite(k_b) && k_b < max_s && (μ_ls + σ_ls * k_b < hi)
                            k_a = k_b; step_k *= 2.0; k_b = min(max_s, k_a + step_k)
                            k_b == k_a && break
                        end
                        if isfinite(k_b) && (μ_ls + σ_ls * k_b < hi)
                            k_b
                        else
                            for _ in 1:64
                                mid = ceil(_safe_midpoint(k_a, k_b))
                                (mid <= k_a || mid >= k_b) && break
                                if μ_ls + σ_ls * mid < hi; k_a = mid; else; k_b = mid; end
                            end
                            k_a
                        end
                    end
                    k_hi >= k_lo || return (0.0, NaN)
                    hi_s = isfinite(k_hi) ? ((k_hi + 0.5 > k_hi) ? (k_hi + 0.5) : nextfloat(k_hi)) : Inf
                else
                    hi_s = Inf
                end
            else
                lo_s = a_raw
                if isfinite(lo_s)
                    if μ_ls + σ_ls * lo_s < lo
                        z_a = lo_s; δ = max(abs(lo_s) * 1e-12, floatmin(Float64)); z_b = z_a + δ
                        while isfinite(z_b) && (μ_ls + σ_ls * z_b < lo)
                            z_a = z_b; δ *= 2.0; z_b = z_a + δ
                        end
                        for _ in 1:64
                            mid = _safe_midpoint(z_a, z_b)
                            (mid == z_a || mid == z_b) && break
                            if μ_ls + σ_ls * mid < lo; z_a = mid; else; z_b = mid; end
                        end
                        lo_s = z_b
                    else
                        z_b = lo_s; δ = max(abs(lo_s) * 1e-12, floatmin(Float64)); z_a = z_b - δ
                        while isfinite(z_a) && (μ_ls + σ_ls * z_a >= lo)
                            z_b = z_a; δ *= 2.0; z_a = z_b - δ
                        end
                        for _ in 1:64
                            mid = _safe_midpoint(z_a, z_b)
                            (mid == z_a || mid == z_b) && break
                            if μ_ls + σ_ls * mid >= lo; z_b = mid; else; z_a = mid; end
                        end
                        lo_s = z_b
                    end
                end
                hi_s = b_raw
                if isfinite(hi_s)
                    if μ_ls + σ_ls * hi_s < hi
                        z_a = hi_s; δ = max(abs(hi_s) * 1e-12, floatmin(Float64)); z_b = z_a + δ
                        while isfinite(z_b) && (μ_ls + σ_ls * z_b < hi)
                            z_a = z_b; δ *= 2.0; z_b = z_a + δ
                        end
                        for _ in 1:64
                            mid = _safe_midpoint(z_a, z_b)
                            (mid == z_a || mid == z_b) && break
                            if μ_ls + σ_ls * mid < hi; z_a = mid; else; z_b = mid; end
                        end
                        hi_s = z_b
                    else
                        z_b = hi_s; δ = max(abs(hi_s) * 1e-12, floatmin(Float64)); z_a = z_b - δ
                        while isfinite(z_a) && (μ_ls + σ_ls * z_a >= hi)
                            z_b = z_a; δ *= 2.0; z_a = z_b - δ
                        end
                        for _ in 1:64
                            mid = _safe_midpoint(z_a, z_b)
                            (mid == z_a || mid == z_b) && break
                            if μ_ls + σ_ls * mid >= hi; z_b = mid; else; z_a = mid; end
                        end
                        hi_s = z_b
                    end
                end
            end
            w_sub, s_sub = _prior_interval_mass_and_sample(prior.ρ, lo_s, hi_s, u)
            if w_sub > 0.0
                s_out = μ_ls + σ_ls * s_sub
                s_out = clamp(s_out, lo, isinf(hi) ? Inf : prevfloat(hi))
                return (w_sub, s_out)
            end
            return (0.0, NaN)
        else
            if _is_integer_lattice_dist(prior.ρ)
                min_s = try Float64(Distributions.minimum(prior.ρ)) catch; -Inf end
                max_s = try Float64(Distributions.maximum(prior.ρ)) catch; Inf end
                a_raw = isinf(hi) ? (hi > 0.0 ? -Inf : Inf) : (hi - μ_ls) / σ_ls
                b_raw = isinf(lo) ? (lo > 0.0 ? -Inf : Inf) : (lo - μ_ls) / σ_ls
                (a_raw == Inf || b_raw == -Inf) && return (0.0, NaN)
                if isfinite(min_s) && (μ_ls + σ_ls * min_s < lo)
                    return (0.0, NaN)
                end
                if isfinite(max_s) && (μ_ls + σ_ls * max_s >= hi)
                    return (0.0, NaN)
                end
                k_lo = if !isfinite(a_raw)
                    min_s
                else
                    k_est = clamp(ceil(a_raw), min_s, max_s)
                    if μ_ls + σ_ls * k_est >= hi
                        step_k = 1.0; k_a = k_est; k_b = min(max_s, k_a + step_k)
                        while isfinite(k_b) && k_b < max_s && (μ_ls + σ_ls * k_b >= hi)
                            k_a = k_b; step_k *= 2.0; k_b = min(max_s, k_a + step_k)
                            k_b == k_a && break
                        end
                        if μ_ls + σ_ls * k_b >= hi
                            Inf
                        else
                            for _ in 1:64
                                mid = floor(_safe_midpoint(k_a, k_b))
                                (mid <= k_a || mid >= k_b) && break
                                if μ_ls + σ_ls * mid >= hi; k_a = mid; else; k_b = mid; end
                            end
                            k_b
                        end
                    else
                        step_k = 1.0; k_b = k_est; k_a = max(min_s, k_b - step_k)
                        while isfinite(k_a) && k_a > min_s && (μ_ls + σ_ls * k_a < hi)
                            k_b = k_a; step_k *= 2.0; k_a = max(min_s, k_b - step_k)
                            k_a == k_b && break
                        end
                        if isfinite(k_a) && (μ_ls + σ_ls * k_a < hi)
                            k_a
                        else
                            for _ in 1:64
                                mid = floor(_safe_midpoint(k_a, k_b))
                                (mid <= k_a || mid >= k_b) && break
                                if μ_ls + σ_ls * mid < hi; k_b = mid; else; k_a = mid; end
                            end
                            k_b
                        end
                    end
                end
                isfinite(k_lo) || return (0.0, NaN)
                lo_sub = k_lo
                k_hi = if !isfinite(b_raw)
                    max_s
                else
                    k_est_hi = clamp(floor(b_raw), min_s, max_s)
                    if μ_ls + σ_ls * k_est_hi < lo
                        step_k = 1.0; k_b = k_est_hi; k_a = max(min_s, k_b - step_k)
                        while isfinite(k_a) && k_a > min_s && (μ_ls + σ_ls * k_a < lo)
                            k_b = k_a; step_k *= 2.0; k_a = max(min_s, k_b - step_k)
                            k_a == k_b && break
                        end
                        if μ_ls + σ_ls * k_a < lo
                            -Inf
                        else
                            for _ in 1:64
                                mid = ceil(_safe_midpoint(k_a, k_b))
                                (mid <= k_a || mid >= k_b) && break
                                if μ_ls + σ_ls * mid < lo; k_b = mid; else; k_a = mid; end
                            end
                            k_a
                        end
                    else
                        step_k = 1.0; k_a = k_est_hi; k_b = min(max_s, k_a + step_k)
                        while isfinite(k_b) && k_b < max_s && (μ_ls + σ_ls * k_b >= lo)
                            k_a = k_b; step_k *= 2.0; k_b = min(max_s, k_a + step_k)
                            k_b == k_a && break
                        end
                        if isfinite(k_b) && (μ_ls + σ_ls * k_b >= lo)
                            k_b
                        else
                            for _ in 1:64
                                mid = ceil(_safe_midpoint(k_a, k_b))
                                (mid <= k_a || mid >= k_b) && break
                                if μ_ls + σ_ls * mid >= lo; k_a = mid; else; k_b = mid; end
                            end
                            k_a
                        end
                    end
                end
                k_hi >= k_lo || return (0.0, NaN)
                hi_sub = isfinite(k_hi) ? ((k_hi + 0.5 > k_hi) ? (k_hi + 0.5) : nextfloat(k_hi)) : Inf
            else
                lo_sub = isinf(hi) ? -Inf : (hi - μ_ls) / σ_ls
                if isfinite(lo_sub)
                    if μ_ls + σ_ls * lo_sub >= hi
                        z_a = lo_sub; δ = max(abs(lo_sub) * 1e-12, floatmin(Float64)); z_b = z_a + δ
                        while isfinite(z_b) && (μ_ls + σ_ls * z_b >= hi)
                            z_a = z_b; δ *= 2.0; z_b = z_a + δ
                        end
                        for _ in 1:64
                            mid = _safe_midpoint(z_a, z_b)
                            (mid == z_a || mid == z_b) && break
                            if μ_ls + σ_ls * mid >= hi; z_a = mid; else; z_b = mid; end
                        end
                        lo_sub = z_b
                    else
                        z_b = lo_sub; δ = max(abs(lo_sub) * 1e-12, floatmin(Float64)); z_a = z_b - δ
                        while isfinite(z_a) && (μ_ls + σ_ls * z_a < hi)
                            z_b = z_a; δ *= 2.0; z_a = z_b - δ
                        end
                        for _ in 1:64
                            mid = _safe_midpoint(z_a, z_b)
                            (mid == z_a || mid == z_b) && break
                            if μ_ls + σ_ls * mid < hi; z_b = mid; else; z_a = mid; end
                        end
                        lo_sub = z_b
                    end
                end
                hi_sub = (lo - μ_ls) / σ_ls
                if isfinite(hi_sub)
                    if μ_ls + σ_ls * hi_sub >= lo
                        z_a = hi_sub; δ = max(abs(hi_sub) * 1e-12, floatmin(Float64)); z_b = z_a + δ
                        while isfinite(z_b) && (μ_ls + σ_ls * z_b >= lo)
                            z_a = z_b; δ *= 2.0; z_b = z_a + δ
                        end
                        for _ in 1:64
                            mid = _safe_midpoint(z_a, z_b)
                            (mid == z_a || mid == z_b) && break
                            if μ_ls + σ_ls * mid >= lo; z_a = mid; else; z_b = mid; end
                        end
                        hi_sub = z_b
                    else
                        z_b = hi_sub; δ = max(abs(hi_sub) * 1e-12, floatmin(Float64)); z_a = z_b - δ
                        while isfinite(z_a) && (μ_ls + σ_ls * z_a < lo)
                            z_b = z_a; δ *= 2.0; z_a = z_b - δ
                        end
                        for _ in 1:64
                            mid = _safe_midpoint(z_a, z_b)
                            (mid == z_a || mid == z_b) && break
                            if μ_ls + σ_ls * mid < lo; z_b = mid; else; z_a = mid; end
                        end
                        hi_sub = z_b
                    end
                end
            end
            w_sub, s_sub = _prior_interval_mass_and_sample(prior.ρ, lo_sub, hi_sub, u)
            if w_sub > 0.0
                s_out = μ_ls + σ_ls * s_sub
                s_out = clamp(s_out, lo, isinf(hi) ? Inf : prevfloat(hi))
                return (w_sub, s_out)
            end
            return (0.0, NaN)
        end
    elseif prior isa DiscreteUnivariateDistribution
        min_supp = try Float64(Distributions.minimum(prior)) catch; -Inf end
        max_supp = try Float64(Distributions.maximum(prior)) catch; Inf end
        k_lo_f = max(ceil(lo), min_supp)
        k_hi_f = if isinf(hi)
            max_supp
        else
            hi_int = isinteger(hi) ? (hi - 1.0) : floor(hi)
            min(hi_int, max_supp)
        end
        (isnan(k_lo_f) || isnan(k_hi_f) || k_hi_f < k_lo_f) && return (0.0, NaN)

        cdf_lo_left = if !isfinite(k_lo_f)
            0.0
        elseif k_lo_f >= Float64(typemax(Int) - 1024)
            1.0 - _safe_ccdf(prior, k_lo_f - 1.0)
        else
            _safe_cdf(prior, k_lo_f - 1.0)
        end
        if cdf_lo_left > 0.5 && isfinite(k_lo_f)
            lc_lo = _safe_logccdf(prior, k_lo_f - 1.0)
            isfinite(lc_lo) || return (0.0, NaN)
            lc_hi = isfinite(k_hi_f) ? _safe_logccdf(prior, k_hi_f) : -Inf
            if isfinite(lc_hi) && lc_hi >= lc_lo
                return (0.0, NaN)
            end
            ratio = isfinite(lc_hi) ? exp(lc_hi - lc_lo) : 0.0
            one_minus_r = max(0.0, 1.0 - ratio)
            one_minus_r <= 0.0 && return (0.0, NaN)
            w = exp(lc_lo) * one_minus_r
            !(w > 0.0 && isfinite(w)) && return (0.0, NaN)
            mix = clamp((1.0 - u) + u * ratio, 1e-300, 1.0)
            target_lc = lc_lo + log(mix)
            val = round(_inv_logccdf_safe(prior, target_lc))
            val = max(k_lo_f, isfinite(k_hi_f) ? min(k_hi_f, val) : val)
            while val > k_lo_f && (val - 1.0 < val) && _safe_logccdf(prior, val - 1.0) <= target_lc
                val -= 1.0
            end
            while (!isfinite(k_hi_f) || val < k_hi_f) && (val + 1.0 > val) && _safe_logccdf(prior, val) > target_lc
                val += 1.0
            end
            return (w, val)
        end

        cdf_hi = if !isfinite(k_hi_f)
            1.0
        elseif k_hi_f >= Float64(typemax(Int) - 1024)
            1.0 - _safe_ccdf(prior, k_hi_f)
        else
            _safe_cdf(prior, k_hi_f)
        end
        w = max(0.0, cdf_hi - cdf_lo_left)
        w <= 0.0 && return (0.0, NaN)
        lo_c = nextfloat(cdf_lo_left)
        hi_c = prevfloat(cdf_hi)
        q_prob = lo_c <= hi_c ? clamp(cdf_lo_left + u * w, lo_c, hi_c) : (cdf_lo_left + 0.5 * w)
        s = _safe_quantile(prior, clamp(q_prob, 0.0, 1.0))
        return (w, clamp(s, k_lo_f, k_hi_f))
    else
        has_atoms_p = _dist_has_atoms(prior)
        p_atom_lo = has_atoms_p ? _atom_prob_comp(prior, lo) : 0.0
        p_atom_hi = (has_atoms_p && isfinite(hi)) ? _atom_prob_comp(prior, hi) : 0.0
        cdf_lo_left = clamp(_safe_cdf(prior, lo) - p_atom_lo, 0.0, 1.0)
        cdf_hi_left = isinf(hi) ? 1.0 : clamp(_safe_cdf(prior, hi) - p_atom_hi, 0.0, 1.0)
        w = if cdf_lo_left > 0.5
            s_lo = has_atoms_p ? _surv_inclusive_comp(prior, lo) : _safe_ccdf(prior, lo)
            s_hi = isinf(hi) ? 0.0 : (has_atoms_p ? _surv_inclusive_comp(prior, hi) : _safe_ccdf(prior, hi))
            max(0.0, s_lo - s_hi)
        else
            max(0.0, cdf_hi_left - cdf_lo_left)
        end
        w <= 0.0 && return (0.0, NaN)
        sample = if p_atom_lo > 0.0 && u * w < p_atom_lo
            lo
        elseif cdf_lo_left > 0.5
            u_cont = p_atom_lo > 0.0 ? clamp((u * w - p_atom_lo) / max(w - p_atom_lo, floatmin(Float64)), 0.0, 1.0) : u
            lc_lo = _safe_logccdf(prior, lo)
            lc_hi = if isinf(hi)
                -Inf
            elseif p_atom_hi > 0.0
                s_hi_inc = _surv_inclusive_comp(prior, hi)
                s_hi_inc > 0.0 ? log(s_hi_inc) : -Inf
            else
                _safe_logccdf(prior, hi)
            end
            if isfinite(lc_lo) && (!isfinite(lc_hi) || lc_hi < lc_lo)
                ratio = isfinite(lc_hi) ? exp(lc_hi - lc_lo) : 0.0
                mix = clamp((1.0 - u_cont) + u_cont * ratio, nextfloat(0.0), 1.0)
                target_lc = lc_lo + log(mix)
                val = _inv_logccdf_safe(prior, target_lc)
                isfinite(val) ? clamp(val, lo, hi) : clamp(lo, lo, hi)
            else
                s_lo = _safe_ccdf(prior, lo)
                s_hi = isinf(hi) ? 0.0 : (has_atoms_p ? _surv_inclusive_comp(prior, hi) : _safe_ccdf(prior, hi))
                s_target = clamp(s_lo - u_cont * (s_lo - s_hi), max(s_hi, nextfloat(0.0)), s_lo)
                val = _inv_logccdf_safe(prior, log(s_target))
                isfinite(val) ? clamp(val, lo, hi) : lo
            end
        else
            q_prob = clamp(cdf_lo_left + u * w, cdf_lo_left, min(cdf_hi_left, prevfloat(1.0)))
            clamp(_safe_quantile(prior, q_prob), lo, hi)
        end
        return (w, sample)
    end
end

"""
    rao_blackwell_posterior(rn::ReactionSystem, u0map, pmap, z_obs::Int,
                            prior::UnivariateDistribution, M::Int;
                            seed::Integer = 1, param::Symbol = :β,
                            initial_condition = :fresh,
                            counter_species = Symbol[],
                            allow_shed_species = false,
                            tol::Float64 = 1e-12,
                            max_beta::Float64 = 1e6,
                            threads::Bool = false) -> RaoBlackwellResult

Exact likelihood-free (Rao–Blackwellised) inference for transmission parameter `param`
given observed final size `z_obs` (ADR-004).
"""
function rao_blackwell_posterior(rn::ReactionSystem, u0map, pmap, z_obs::Int,
                                 prior::UnivariateDistribution, M::Int;
                                 seed::Integer = 1, param::Symbol = :β,
                                 initial_condition = :fresh,
                                 counter_species::AbstractVector{Symbol} = Symbol[],
                                 allow_shed_species::Bool = false,
                                 tol::Float64 = 1e-12,
                                 max_beta::Float64 = 1e6,
                                 threads::Bool = false)
    M >= 1 || throw(ArgumentError("Number of tapes M must be >= 1."))
    validate_initial_condition(initial_condition)
    unit_rep = _extract_unit_beta_scale(rn, pmap, param;
                                        counter_species = counter_species,
                                        allow_shed_species = allow_shed_species)
    _get_cached_auto_exits_vec(unit_rep)
    _get_cached_het_dists(unit_rep)
    _get_cached_l1_inf_pos(unit_rep)
    adapted_rb = unit_rep.structural.adapted
    meta_rb = adapted_rb.system_metadata
    if meta_rb !== nothing && meta_rb.interventions !== nothing
        throw(ArgumentError("`rao_blackwell_posterior` does not support embedded `@interventions`; simulate with `SellkeHybrid()`."))
    end
    u0_vec = u0map isa AbstractVector{<:Integer} ? Int.(u0map) :
             (Base.@lock _SYMBOLICS_LOCK resolve_u0(adapted_rb, u0map))
    length(u0_vec) == length(adapted_rb.species) ||
        throw(ArgumentError("u0 length $(length(u0_vec)) does not match $(length(adapted_rb.species)) species."))
    all(>=(0), u0_vec) || throw(ArgumentError("Initial species counts must be non-negative integers."))
    validate_initial_history(initial_condition, adapted_rb, u0_vec)
    n_total_rb = sum(u0_vec[d_sp] for d_sp in unit_rep.level1.classes)
    (0 <= z_obs <= n_total_rb) ||
        throw(ArgumentError("Observed final size z_obs=$z_obs must satisfy 0 <= z_obs <= $n_total_rb."))

    weights = Vector{Float64}(undef, M)
    intervals = Vector{BetaInterval}(undef, M)
    samples = fill(NaN, M)

    function _eval_rep!(r::Int)
        tape = SellkeNoise(seed, r)
        iv = beta_interval(unit_rep, u0_vec, z_obs, tape;
                           initial_condition = initial_condition,
                           tol = tol, max_beta = max_beta)
        intervals[r] = iv
        if !iv.nonempty
            weights[r] = 0.0
            return
        end
        u = draw_uniform(tape, LANE_INIT, 0, 9001, 1)
        w, s = _prior_interval_mass_and_sample(prior, iv.lo, iv.hi, u)
        weights[r] = w
        if w > 0.0
            samples[r] = s
        end
        return
    end

    if threads && Threads.nthreads() > 1
        Threads.@threads for r in 1:M
            _eval_rep!(r)
        end
    else
        for r in 1:M
            _eval_rep!(r)
        end
    end

    n_nonempty = count(>(0.0), weights)
    w_max = isempty(weights) ? 0.0 : maximum(weights)
    if w_max > 0.0 && isfinite(w_max)
        sum_ws = 0.0
        sum_w2s = 0.0
        for w in weights
            ws = w / w_max
            sum_ws += ws
            sum_w2s += ws * ws
        end
        mean_ws = sum_ws / M
        ev_mean = w_max * mean_ws
        var_ws = M > 1 ? sum((w / w_max - mean_ws)^2 for w in weights) / (M - 1) : 0.0
        ev_se = w_max * sqrt(var_ws / M)
        ess = sum_w2s > 0.0 ? (sum_ws * sum_ws) / sum_w2s : 0.0
    else
        ev_mean = sum(weights) / M
        ev_var = M > 1 ? sum((w - ev_mean)^2 for w in weights) / (M - 1) : 0.0
        ev_se = sqrt(ev_var / M)
        ess = 0.0
    end

    return RaoBlackwellResult(z_obs, ev_mean, ev_se, ess, n_nonempty, weights, intervals, samples)
end
