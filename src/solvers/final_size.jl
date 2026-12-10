# ===========================================================================
# Level-1 Exact Final-Size Engine (SellkeFinalSize), Closed-Form beta_interval
# & Rao-Blackwellised Likelihood-Free Inference (ADR-002, ADR-004, ADR-005)
# ===========================================================================

"""
    SellkeFinalSize()

Time-free Level-1 Sellke least-closure final-size engine (ADR-002).
Uses lazy `O(Z)` Rényi order-statistic spacings (`LANE_Q_ORD`) for homogeneous classes
and sorted `LANE_Q_IND` thresholds for heterogeneous susceptibility classes.
Guaranteed pathwise identical to `SellkeIndividual()` run to extinction on all Level-1
models (`T1`–`T7a`, `T8`, `T9`, `T21`) under the same `SellkeNoise` (ADR-004).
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
    noise::SellkeNoise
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
    noise::SellkeNoise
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
    n_nonempty::Int               # Number of tapes with nonempty [lo, hi)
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
    v = c.auto_exits_vec
    v !== nothing && return v::Vector{Union{Nothing, CompiledAutonomousExit}}
    Base.@lock c.lock begin
        c.auto_exits_vec !== nothing && return c.auto_exits_vec::Vector{Union{Nothing, CompiledAutonomousExit}}
        dict = compile_autonomous_exits(report)
        n_sp = length(report.structural.adapted.species)
        vec = Vector{Union{Nothing, CompiledAutonomousExit}}(nothing, n_sp)
        for (k, val) in dict
            vec[k] = val
        end
        c.auto_exits_dict = dict
        c.auto_exits_vec = vec
        return vec
    end
end

function _get_cached_het_dists(report::CompilationReport)
    c = report.cache
    v = c.het_dists
    v !== nothing && return v::Tuple{Vector{Union{Nothing, UnivariateDistribution}}, Vector{Union{Nothing, UnivariateDistribution}}}
    Base.@lock c.lock begin
        c.het_dists !== nothing && return c.het_dists::Tuple{Vector{Union{Nothing, UnivariateDistribution}}, Vector{Union{Nothing, UnivariateDistribution}}}
        res = _compile_species_heterogeneity(report.structural.adapted, report.param_values)
        c.het_dists = res
        return res
    end
end

function _choose_entry_compartment(noise::SellkeNoise, P_row::AbstractVector{Float64},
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
                                      noise::SellkeNoise;
                                      first_hop = nothing,
                                      max_hops::Int = 10_000_000)
    fill!(ΔΛ, 0.0)
    u = _dest_to_int(u_start)
    hop = 1
    nD = length(l1.classes)
    B = l1.B
    sh = l1.shedding
    while u != 0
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
        @inbounds eff_sev[u] += ι * τ
        c_col = @inbounds inf_pos[u]
        if c_col > 0
            eff_τ = ι * τ
            @inbounds for b in 1:nD
                ΔΛ[b] += B[b, c_col] * eff_τ
            end
        end
        # Proved shed-species compound-Poisson exact pressure (T19, ADR-005 §4):
        # K ~ Poisson(ρ * ι * τ), total environmental lifetime L ~ Gamma(K, 1 / δ)
        if sh !== nothing
            u_loc = findfirst(==(u), l1.autonomous)
            if u_loc !== nothing
                for (w_loc, w_sp) in enumerate(sh.shed_species)
                    ρ = sh.shed_rates[u_loc, w_loc]
                    ρ > 0.0 || continue
                    λ_shed = ρ * ι * τ
                    k_quanta = round(Int, draw_from_dist(noise, LANE_DWELL, Poisson(λ_shed),
                                                         entity_id, 5000 + w_loc, hop))
                    if k_quanta > 0
                        L_tot = draw_from_dist(noise, LANE_DWELL, Gamma(Float64(k_quanta), 1.0 / sh.clearance_rates[w_loc]),
                                               entity_id, 6000 + w_loc, hop)
                        @inbounds raw_sev[w_sp] += L_tot
                        @inbounds eff_sev[w_sp] += L_tot
                        w_col = @inbounds inf_pos[w_sp]
                        if w_col > 0
                            @inbounds for b in 1:nD
                                ΔΛ[b] += B[b, w_col] * L_tot
                            end
                        end
                    end
                end
            end
        end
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
                    noise::Union{Nothing, SellkeNoise} = nothing,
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

function final_size(report::CompilationReport, u0map;
                    noise::Union{Nothing, SellkeNoise} = nothing,
                    seed::Integer = 1,
                    replicate::Integer = 1,
                    initial_condition = :fresh)
    validate_initial_condition(initial_condition)
    if report.level !== :final_size || report.level1 === nothing
        throw(ArgumentError("SellkeFinalSize requires a model classified at `:final_size` (L1.0–L1.7); got `:$(report.level)`. Reasons: $(join(report.reasons, "; "))"))
    end

    sc = report.structural
    adapted = sc.adapted
    l1 = report.level1
    u0 = u0map isa AbstractVector{<:Integer} ? Int.(u0map) : resolve_u0(adapted, u0map)
    length(u0) == length(adapted.species) ||
        throw(ArgumentError("u0 length $(length(u0)) does not match $(length(adapted.species)) species."))
    all(>=(0), u0) || throw(ArgumentError("Initial species counts must be non-negative integers."))

    tape = noise === nothing ? SellkeNoise(seed, replicate) : noise
    auto_exits = _get_cached_auto_exits_vec(report)
    sus_dists, inf_dists = _get_cached_het_dists(report)

    nD = length(l1.classes)
    n_sp = length(adapted.species)
    inf_pos = _get_cached_l1_inf_pos(report)

    raw_sev = zeros(Float64, n_sp)
    eff_sev = zeros(Float64, n_sp)
    Λ = zeros(Float64, nD)
    ΔΛ = zeros(Float64, nD)

    # 1. Accumulate pressure from initial founders in autonomous compartments (ascending species idx)
    founder_seq = 0
    for u_idx in l1.autonomous
        m_u = u0[u_idx]
        spec_u = @inbounds auto_exits[u_idx]
        for occ_idx in 1:m_u
            founder_seq += 1
            eid = pack_entity_id(0, founder_seq)
            fhop = (spec_u !== nothing && spec_u.policy !== :absorbing) ?
                   sample_initial_autonomous_hop(tape, spec_u, initial_condition,
                                                 adapted.species_names[u_idx], occ_idx, eid) :
                   nothing
            _accumulate_autonomous_case!(ΔΛ, raw_sev, eff_sev, u_idx, eid,
                                         l1, inf_pos, auto_exits, inf_dists, tape;
                                         first_hop = fhop)
            @inbounds for b in 1:nD
                Λ[b] += ΔΛ[b]
            end
        end
    end

    # 2. Prepare per-class threshold streams (lazy O(Z) Rényi for homogeneous; sorted for heterogeneous)
    n_init = [u0[d_sp] for d_sp in l1.classes]
    Z = zeros(Int, nD)
    is_het = [sus_dists[d_sp] !== nothing for d_sp in l1.classes]

    # Homogeneous lazy state
    Q_next = fill(Inf, nD)
    # Heterogeneous pre-sorted (Q, agent_id) pairs
    het_pairs = Vector{Vector{Tuple{Float64, Int}}}(undef, nD)

    for a in 1:nD
        na = n_init[a]
        if na == 0
            het_pairs[a] = Tuple{Float64, Int}[]
            continue
        end
        if is_het[a]
            d_sus = sus_dists[l1.classes[a]]
            pairs = Vector{Tuple{Float64, Int}}(undef, na)
            for ag in 1:na
                α = draw_from_dist(tape, LANE_HET_SUS, d_sus, a, 0, ag)
                e = draw_exp(tape, LANE_Q_IND, a, 0, ag)
                q = α > 0.0 ? e / α : Inf
                pairs[ag] = (q, ag)
            end
            sort!(pairs)
            het_pairs[a] = pairs
            Q_next[a] = pairs[1][1]
        else
            het_pairs[a] = Tuple{Float64, Int}[]
            e1 = draw_exp(tape, LANE_Q_ORD, a, 0, 1)
            Q_next[a] = e1 / Float64(na)
        end
    end

    # 3. Least-closure fixed point loop (order-independent by Tarski monotonicity)
    min_margin = Inf
    changed = true
    while changed
        changed = false
        for a in 1:nD
            while Z[a] < n_init[a] && Q_next[a] <= Λ[a]
                changed = true
                min_margin = min(min_margin, abs(Λ[a] - Q_next[a]))
                Z[a] += 1
                k = Z[a]
                eid = is_het[a] ? pack_entity_id(a, het_pairs[a][k][2]) : pack_entity_id(a, k)
                u_entry = _choose_entry_compartment(tape, @view(l1.P[a, :]), l1.autonomous, eid)
                _accumulate_autonomous_case!(ΔΛ, raw_sev, eff_sev, u_entry, eid,
                                             l1, inf_pos, auto_exits, inf_dists, tape)
                @inbounds for b in 1:nD
                    Λ[b] += ΔΛ[b]
                end

                # Advance next threshold lazily
                if k < n_init[a]
                    if is_het[a]
                        Q_next[a] = het_pairs[a][k + 1][1]
                    else
                        ek = draw_exp(tape, LANE_Q_ORD, a, 0, k + 1)
                        Q_next[a] = Q_next[a] + ek / Float64(n_init[a] - k)
                    end
                else
                    Q_next[a] = Inf
                end
            end
        end
    end

    # Include margins to first uninfected threshold in each class
    for a in 1:nD
        if Z[a] < n_init[a] && isfinite(Q_next[a])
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

function _extract_unit_beta_scale(rn::ReactionSystem, pmap, param::Symbol)
    # Verify that B scales linearly with `param`: compare p[param]=1.0 and p[param]=2.0
    p_dict = Dict{Symbol, Float64}()
    for kv in pmap
        k = kv.first isa Symbol ? kv.first : _species_symbol(kv.first)
        p_dict[k] = Float64(kv.second)
    end
    haskey(p_dict, param) || throw(ArgumentError("Parameter `:$param` not found in parameter map."))
    p1 = [k == param ? (k => 1.0) : (k => v) for (k, v) in p_dict]
    p2 = [k == param ? (k => 2.0) : (k => v) for (k, v) in p_dict]
    r1 = classify(rn, p1)
    r2 = classify(rn, p2)
    (r1.level === :final_size && r2.level === :final_size && r1.level1 !== nothing && r2.level1 !== nothing) ||
        throw(ArgumentError("beta_interval requires a `:final_size` Level-1 model."))
    B1 = r1.level1.B
    B2 = r2.level1.B
    if size(B1) != size(B2) || !isapprox(B2, 2.0 .* B1; rtol = 1e-11, atol = 1e-13)
        throw(ArgumentError("Infection matrix B does not scale linearly with parameter `:$param`."))
    end
    return r1
end

"""
    beta_interval(rn::ReactionSystem, u0map, pmap, z_obs::Int, noise::SellkeNoise;
                  param::Symbol = :β, initial_condition = :fresh,
                  tol::Float64 = 1e-12, max_beta::Float64 = 1e6) -> BetaInterval

Compute the exact parameter interval `[lo, hi)` such that `Z(β; noise) == z_obs`
(ADR-004):

- **Single-type (`|D| == 1`):** Closed-form exact formula
  `L_z = max_{0 <= k < z} Q_{(k+1)} / S_k`, `U_z = Q_{(z+1)} / S_z` (`∞` if `z == n`).
- **Multitype (`|D| > 1`):** Monotone bisection on scalar multiplier `param` scaling `B`.
"""
function beta_interval(rn::ReactionSystem, u0map, pmap, z_obs::Int, noise::SellkeNoise;
                       param::Symbol = :β,
                       initial_condition = :fresh,
                       tol::Float64 = 1e-12,
                       max_beta::Float64 = 1e6)
    validate_initial_condition(initial_condition)
    r1 = _extract_unit_beta_scale(rn, pmap, param)
    return beta_interval(r1, u0map, z_obs, noise; tol = tol, max_beta = max_beta)
end

"""
    beta_interval(unit_beta_report::CompilationReport, u0map, z_obs::Int, noise::SellkeNoise;
                  tol = 1e-12, max_beta = 1e6) -> BetaInterval

Fast path when `unit_beta_report` is already classified with `param => 1.0`.
"""
function beta_interval(unit_report::CompilationReport, u0map, z_obs::Int, noise::SellkeNoise;
                       tol::Float64 = 1e-12, max_beta::Float64 = 1e6)
    (unit_report.level === :final_size && unit_report.level1 !== nothing) ||
        throw(ArgumentError("beta_interval requires a Level-1 `:final_size` CompilationReport."))

    sc = unit_report.structural
    adapted = sc.adapted
    l1 = unit_report.level1
    u0 = u0map isa AbstractVector{<:Integer} ? Int.(u0map) : resolve_u0(adapted, u0map)
    nD = length(l1.classes)
    n_total = sum(u0[d_sp] for d_sp in l1.classes)
    (0 <= z_obs <= n_total) ||
        throw(ArgumentError("Observed final size z_obs=$z_obs must satisfy 0 <= z_obs <= $n_total."))

    if nD == 1
        # Exact closed-form single-type interval [L_z, U_z) (ADR-004)
        n = u0[l1.classes[1]]
        auto_exits = _get_cached_auto_exits_vec(unit_report)
        sus_dists, inf_dists = _get_cached_het_dists(unit_report)
        inf_pos = _get_cached_l1_inf_pos(unit_report)
        n_sp = length(adapted.species)
        raw_sev = zeros(Float64, n_sp)
        eff_sev = zeros(Float64, n_sp)
        ΔS = zeros(Float64, 1)

        # Initial unscaled pressure S_0 from founders
        S_cur = 0.0
        founder_seq = 0
        for u_idx in l1.autonomous
            for _ in 1:u0[u_idx]
                founder_seq += 1
                eid = pack_entity_id(0, founder_seq)
                _accumulate_autonomous_case!(ΔS, raw_sev, eff_sev, u_idx, eid,
                                             l1, inf_pos, auto_exits, inf_dists, noise)
                S_cur += ΔS[1]
            end
        end

        is_het = sus_dists[l1.classes[1]] !== nothing
        het_pairs = Tuple{Float64, Int}[]
        if is_het && n > 0
            d_sus = sus_dists[l1.classes[1]]
            resize!(het_pairs, n)
            for ag in 1:n
                α = draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, 0, ag)
                e = draw_exp(noise, LANE_Q_IND, 1, 0, ag)
                het_pairs[ag] = (α > 0.0 ? e / α : Inf, ag)
            end
            sort!(het_pairs)
        end

        # Helper to fetch k-th threshold lazily (for homogeneous) or from sorted het_pairs
        Q_prev = 0.0
        next_q = function (k::Int)
            if is_het
                return het_pairs[k][1]
            else
                ek = draw_exp(noise, LANE_Q_ORD, 1, 0, k)
                Q_prev += ek / Float64(n - k + 1)
                return Q_prev
            end
        end

        if z_obs == 0
            if n == 0 || S_cur == 0.0
                return BetaInterval(0.0, Inf, true, 0, noise)
            end
            q1 = next_q(1)
            hi = q1 / S_cur
            return BetaInterval(0.0, hi, 0.0 < hi, 0, noise)
        end

        # z_obs >= 1
        if S_cur == 0.0
            return BetaInterval(Inf, 0.0, false, z_obs, noise)
        end

        lo = 0.0
        for k in 1:z_obs
            qk = next_q(k)
            lo = max(lo, qk / S_cur)
            eid = is_het ? pack_entity_id(1, het_pairs[k][2]) : pack_entity_id(1, k)
            u_entry = _choose_entry_compartment(noise, @view(l1.P[1, :]), l1.autonomous, eid)
            _accumulate_autonomous_case!(ΔS, raw_sev, eff_sev, u_entry, eid,
                                         l1, inf_pos, auto_exits, inf_dists, noise)
            S_cur += ΔS[1]
        end

        hi = if z_obs == n
            Inf
        else
            q_next = next_q(z_obs + 1)
            q_next / S_cur
        end

        return BetaInterval(lo, hi, lo < hi, z_obs, noise)
    else
        # Multitype: monotone bisection on scalar multiplier `c >= 0` scaling B
        function z_of_c(c::Float64)::Int
            l1_c = Level1Data(l1.classes, l1.infectious, l1.autonomous, c .* l1.B, l1.P, l1.rates)
            rep_c = CompilationReport(sc, :final_size, unit_report.classic, unit_report.equivalence,
                                      unit_report.proof_status, unit_report.pruned_reactions,
                                      unit_report.active_reactions, unit_report.param_values,
                                      l1_c, unit_report.reasons, unit_report.warnings)
            return final_size(rep_c, u0; noise = noise).total_infected
        end

        # Find lower bound L = inf { c >= 0 : Z(c) >= z_obs }
        lo = if z_obs == 0
            0.0
        else
            hi_search = 1.0
            while hi_search < max_beta && z_of_c(hi_search) < z_obs
                hi_search *= 2.0
            end
            if z_of_c(hi_search) < z_obs
                return BetaInterval(Inf, 0.0, false, z_obs, noise)
            end
            a_b, b_b = 0.0, hi_search
            while b_b - a_b > tol * max(1.0, b_b)
                mid = 0.5 * (a_b + b_b)
                if z_of_c(mid) >= z_obs
                    b_b = mid
                else
                    a_b = mid
                end
            end
            b_b
        end

        # Find upper bound U = inf { c >= 0 : Z(c) > z_obs }
        hi = if z_obs == n_total
            Inf
        else
            hi_search = max(1.0, lo * 2.0)
            while hi_search < max_beta && z_of_c(hi_search) <= z_obs
                hi_search *= 2.0
            end
            if z_of_c(hi_search) <= z_obs
                Inf
            else
                a_b, b_b = lo, hi_search
                while b_b - a_b > tol * max(1.0, b_b)
                    mid = 0.5 * (a_b + b_b)
                    if z_of_c(mid) > z_obs
                        b_b = mid
                    else
                        a_b = mid
                    end
                end
                b_b
            end
        end

        nonempty = (lo < hi) && (z_of_c(0.5 * (lo + (isfinite(hi) ? hi : max(lo + 1.0, 2.0 * lo)))) == z_obs)
        return BetaInterval(lo, hi, nonempty, z_obs, noise)
    end
end

"""
    rao_blackwell_posterior(rn::ReactionSystem, u0map, pmap, z_obs::Int,
                            prior::UnivariateDistribution, M::Int;
                            seed::Integer = 1, param::Symbol = :β) -> RaoBlackwellResult

Exact likelihood-free (Rao–Blackwellised) inference for transmission parameter `param`
given observed final size `z_obs` (ADR-004).

For each tape `r = 1..M`:
- Computes exact interval `A_r = [lo_r, hi_r)` via `beta_interval`.
- Computes exact prior probability mass `w_r = Π(A_r) = cdf(prior, hi_r) - cdf(prior, lo_r)`.
- Draws conditional posterior sample `β_r ~ Truncated(prior, lo_r, hi_r)` via inverse CDF.

Properties:
- `evidence_mean = mean(w)` is an **unbiased** estimator of the exact marginal likelihood `P(Z = z_obs)`.
- Importance-weighted pairs `(samples[r], weights[r])` target the **exact** posterior `π(β | Z = z_obs)`.
"""
function rao_blackwell_posterior(rn::ReactionSystem, u0map, pmap, z_obs::Int,
                                 prior::UnivariateDistribution, M::Int;
                                 seed::Integer = 1, param::Symbol = :β)
    M >= 1 || throw(ArgumentError("Number of tapes M must be >= 1."))
    unit_rep = _extract_unit_beta_scale(rn, pmap, param)

    weights = Vector{Float64}(undef, M)
    intervals = Vector{BetaInterval}(undef, M)
    samples = fill(NaN, M)
    n_nonempty = 0

    for r in 1:M
        tape = SellkeNoise(seed, r)
        iv = beta_interval(unit_rep, u0map, z_obs, tape)
        intervals[r] = iv
        if !iv.nonempty
            weights[r] = 0.0
            continue
        end
        cdf_lo = Float64(cdf(prior, iv.lo))
        cdf_hi = isinf(iv.hi) ? 1.0 : Float64(cdf(prior, iv.hi))
        w = max(0.0, cdf_hi - cdf_lo)
        weights[r] = w
        if w > 0.0
            n_nonempty += 1
            u = draw_uniform(tape, LANE_INIT, 0, 0, 1)
            q_prob = cdf_lo + u * w
            samples[r] = Float64(quantile(prior, clamp(q_prob, 1e-15, 1.0 - 1e-15)))
        end
    end

    ev_mean = sum(weights) / M
    ev_var = M > 1 ? sum((w - ev_mean)^2 for w in weights) / (M - 1) : 0.0
    ev_se = sqrt(ev_var / M)
    sum_w = sum(weights)
    sum_w2 = sum(w * w for w in weights)
    ess = sum_w2 > 0.0 ? (sum_w * sum_w) / sum_w2 : 0.0

    return RaoBlackwellResult(z_obs, ev_mean, ev_se, ess, n_nonempty, weights, intervals, samples)
end
