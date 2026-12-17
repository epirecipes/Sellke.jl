# ===========================================================================
# Non-Centered Sellke Bayesian Inference (NCP-ESS & Tempered NCP-SMC)
# (Neal & Roberts 2005; Murray, Adams & MacKay 2010; Xiang & Neal 2016)
# ===========================================================================
#
# Reparameterizes a Sellke epidemic trajectory via a standard Gaussian latent
# vector z ~ N(0, I_D) mapped through the exact probability integral transform
# U_d = Φ(z_d) = 0.5 * erfc(-z_d / sqrt(2)) inside `GaussianSellkeNoise`.
# Every Sellke solver becomes a deterministic map (θ, z) ↦ X(t; θ, z), unlocking:
#   1. `ncp_elliptical_slice` — tuning-free Murray–Adams–MacKay Elliptical Slice
#      Sampling on latent trajectories z coupled with adaptive non-centered
#      parameter updates on θ.
#   2. `ncp_smc` — adaptively tempered Sequential Monte Carlo over (θ, z) with
#      unbiased log marginal likelihood (evidence) for Bayesian model comparison.

"""
    GaussianSellkeNoise(z::Vector{Float64}, n_thresh::Int, n_dwell::Int;
                        fallback::SellkeNoise = SellkeNoise(1, 1))

Non-centered Gaussian Sellke noise tape (`<: AbstractSellkeNoise`) mapping a latent
vector `z ~ N(0, I_D)` injectively into open-interval uniforms `U_d = Φ(z_d) ∈ (0, 1)`
across the supported Sellke lanes:
- Threshold draws (`LANE_Q_ORD`, `LANE_Q_IND`) read coordinates `1:n_thresh`.
- Autonomous dwell draws (`LANE_DWELL`) read coordinates `(n_thresh + 1):(n_thresh + n_dwell)`.
- Branching / driven-outcome draws (`LANE_BRANCH`) read coordinates
  `(n_thresh + n_dwell + 1):(n_thresh + n_dwell + n_branch)` (with `sub_id ∈ {0, 1, 2, 3}` kept disjoint).
- Unmapped lanes (e.g. `LANE_HET_SUS`, `LANE_HET_INF`, `LANE_REENTRY`, `LANE_CHANNEL`,
  `LANE_INIT`, `LANE_THRESH`, `LANE_DONOR`) are rejected by the lane census in
  [`ncp_elliptical_slice`](@ref), [`ncp_smc`](@ref), [`centered_da_mcmc`](@ref),
  [`asis_sellke_mcmc`](@ref), and [`discrete_episode_mcmc`](@ref) unless
  `allow_frozen_fallback = true` is explicitly passed.
"""
struct GaussianSellkeNoise <: AbstractSellkeNoise
    z::Vector{Float64}
    n_thresh::Int
    n_dwell::Int
    fallback::SellkeNoise
    n_founders::Int
    n_classes::Int
    n_groups_per_class::Int
    class_stride::Int
    n_agents::Int
    n_stages::Int
    n_sub_comp::Int
    n_sub_ext::Int
    n_branch::Int
    strict::Bool
    function GaussianSellkeNoise(z::AbstractVector{<:Real}, n_thresh::Integer, n_dwell::Integer;
                                 fallback::SellkeNoise = SellkeNoise(1, 1),
                                 n_founders::Integer = 0,
                                 n_classes::Integer = 1,
                                 n_groups_per_class::Integer = 1,
                                 class_stride::Integer = max(1, Int(n_thresh)),
                                 n_agents::Integer = 0,
                                 n_stages::Integer = 1,
                                 n_sub_comp::Integer = 1,
                                 n_sub_ext::Integer = 0,
                                 n_branch::Integer = 0,
                                 strict::Bool = false)
        nt = Int(n_thresh)
        nd = Int(n_dwell)
        (nt >= 0 && nd >= 0) || throw(ArgumentError("n_thresh and n_dwell must be >= 0."))
        zv = Float64.(collect(z))
        nf = max(0, Int(n_founders))
        nc = max(1, Int(n_classes))
        ng = max(1, Int(n_groups_per_class))
        cs = max(1, Int(class_stride))
        na = Int(n_agents) > 0 ? Int(n_agents) : (nf > 0 ? (nf + nc * cs) : max(2, 2 * cs))
        ns = max(1, Int(n_stages))
        nsc = max(0, Int(n_sub_comp))
        nse = max(0, Int(n_sub_ext))
        nb = max(0, Int(n_branch))
        return new(zv, nt, nd, fallback, nf, nc, ng, cs, na, ns, nsc, nse, nb, strict)
    end
end

function GaussianSellkeNoise(z::AbstractVector{<:Real}, dims::NamedTuple;
                             fallback::SellkeNoise = SellkeNoise(1, 1),
                             strict::Bool = false)
    return GaussianSellkeNoise(
        z, dims.n_thresh, dims.n_dwell;
        fallback = fallback,
        n_founders = get(dims, :n_founders, 0),
        n_classes = get(dims, :n_classes, 1),
        n_groups_per_class = get(dims, :n_groups_per_class, 1),
        class_stride = get(dims, :class_stride, max(1, dims.n_thresh)),
        n_agents = get(dims, :n_agents, 0),
        n_stages = get(dims, :n_stages, 1),
        n_sub_comp = get(dims, :n_sub_comp, 1),
        n_sub_ext = get(dims, :n_sub_ext, 0),
        n_branch = get(dims, :n_branch, 0),
        strict = strict,
    )
end

"""
    gaussian_noise_dim(prob::SellkeProblem; extra::Integer = 0) -> NamedTuple

Compile an injective coordinate layout `(n_thresh, n_dwell, n_branch, total_dim, ...)`
for [`GaussianSellkeNoise`](@ref) reserving strictly disjoint Gaussian coordinates for
founders (`cls == 0`), secondary cases (`cls >= 1`), multi-stage hops, competing/external
dwell sub-indices, and autonomous branching draws.
"""
function gaussian_noise_dim(prob::SellkeProblem; extra::Integer = 0)
    sc = prob.report.structural
    ad = sc.adapted
    auto_specs = compile_autonomous_exits(prob.report)
    plan = _get_cached_driven_plan(prob.report, prob.exit_grouping)
    n_classes = max(1, length(sc.driven))
    # Count structural maximum driven exit groups per class (even if a base parameter is 0 and pruned in Pass 2!).
    # Mirror `_build_driven_exit_groups`: each `@flow`-multiplied or custom-threshold reaction forms its own group.
    fspec_meta = ad.system_metadata === nothing ? nothing : ad.system_metadata.flow_spec
    struct_max_g = 1
    for d_sp in sc.driven
        n_sep = 0
        n_reg = 0
        n_reg_inf = 0
        for r in eachindex(ad.reactions)
            sc.reaction_sources[r] == d_sp || continue
            m = ad.reactions[r].misc
            is_flow_rx = fspec_meta !== nothing && m isa NamedTuple && haskey(m, :sellke_rx) &&
                         haskey(fspec_meta.rx_multipliers, m.sellke_rx)
            has_thresh = m isa NamedTuple && haskey(m, :sellke_threshold) && m.sellke_threshold !== nothing
            if is_flow_rx || has_thresh
                n_sep += 1
            else
                n_reg += 1
                if prob.exit_grouping === :role && _is_driven_rx_infection(sc, ad, r)
                    n_reg_inf += 1
                end
            end
        end
        g_sp = if prob.exit_grouping === :combined
            n_sep + (n_reg > 0 ? 1 : 0)
        elseif prob.exit_grouping === :role
            n_sep + (n_reg_inf > 0 ? 1 : 0) + (n_reg - n_reg_inf)
        else
            n_sep + n_reg
        end
        struct_max_g = max(struct_max_g, g_sp)
    end
    n_groups_per_class = max(1, struct_max_g, isempty(plan.groups_by_class) ? 1 : maximum(length, plan.groups_by_class))
    class_stride = isempty(sc.driven) ? max(1, sum(Int, prob.u0)) :
                   max(1, maximum(Int(prob.u0[s]) for s in sc.driven))
    nt = max(1, n_classes * n_groups_per_class * class_stride)

    n_founders = isempty(sc.driven) ? max(1, sum(Int, prob.u0)) :
                 max(1, sum(Int(prob.u0[a]) for a in sc.autonomous; init = 0),
                     sum(Int(prob.u0[a]) for a in plan.active_auto; init = 0))
    max_cls = max(n_classes, length(plan.groups), n_classes * n_groups_per_class)
    n_agents = n_founders + max_cls * class_stride
    n_stages = max(1, count(a -> haskey(auto_specs, a) && _is_active_auto_spec(auto_specs[a]), sc.autonomous))
    n_sub_comp = maximum((haskey(auto_specs, a) && auto_specs[a].policy === :competing) ?
                         length(auto_specs[a].dists) : 0 for a in sc.autonomous; init = 0)
    n_sub_ext = maximum((haskey(auto_specs, a) && auto_specs[a].policy === :composite) ?
                        length(auto_specs[a].ext_dists) : 0 for a in sc.autonomous; init = 0)
    n_sub_total = 1 + n_sub_comp + n_sub_ext
    # Ensure sufficient dwell slots for both layout-aware and legacy 3-arg interleaved constructors
    n_agents_legacy = max(n_agents, 2 * max(n_founders, max_cls * class_stride))
    nd = max(1, n_agents_legacy * n_stages * n_sub_total)

    has_struct_multi_out = any(d_sp -> count(r -> sc.reaction_sources[r] == d_sp, eachindex(ad.reactions)) > 1, sc.driven)
    has_branch = any(a -> haskey(auto_specs, a) &&
                          ((auto_specs[a].policy === :markov && length(auto_specs[a].rx_idxs) > 1) ||
                           auto_specs[a].policy in (:branching, :composite)), sc.autonomous) ||
                 any(g -> length(g.outcome_nets) > 1, plan.groups) || has_struct_multi_out
    # Reserve 4 disjoint sub_id slots per (agent, stage):
    # sub_id = 0 (autonomous), sub_id = 1 (driven outcome), sub_id = 2 (grouped reaction label),
    # sub_id = 3 (Level-1 counter-distinct outcome refinement)
    nb = has_branch ? (4 * n_agents * n_stages) : 0
    ex = max(0, Int(extra))
    return (n_thresh = nt, n_dwell = nd, n_branch = nb,
            n_founders = n_founders, n_classes = n_classes,
            n_groups_per_class = n_groups_per_class, class_stride = class_stride,
            n_agents = n_agents, n_stages = n_stages,
            n_sub_comp = n_sub_comp, n_sub_ext = n_sub_ext,
            total_dim = nt + nd + nb + ex)
end

next_replicate(noise::GaussianSellkeNoise, rep::Integer) =
    GaussianSellkeNoise(noise.z, noise.n_thresh, noise.n_dwell;
                        fallback = next_replicate(noise.fallback, rep),
                        n_founders = noise.n_founders,
                        n_classes = noise.n_classes,
                        n_groups_per_class = noise.n_groups_per_class,
                        class_stride = noise.class_stride,
                        n_agents = noise.n_agents,
                        n_stages = noise.n_stages,
                        n_sub_comp = noise.n_sub_comp,
                        n_sub_ext = noise.n_sub_ext,
                        n_branch = noise.n_branch,
                        strict = noise.strict)

@inline _noise_seed(noise::GaussianSellkeNoise)::UInt64 = noise.fallback.seed
@inline _noise_replicate(noise::GaussianSellkeNoise)::UInt64 = noise.fallback.replicate

@inline function _std_norm_cdf(z::Float64)::Float64
    u = 0.5 * SpecialFunctions.erfc(-z * 0.7071067811865475)  # 1 / sqrt(2)
    return clamp(u, nextfloat(0.0), prevfloat(1.0))
end

@inline function _std_norm_neglogccdf(z::Float64)::Float64
    e = -Float64(Distributions.logccdf(Distributions.Normal(), z))
    return e > 0.0 ? e : nextfloat(0.0)
end

@inline function _gaussian_agent_slot(noise::GaussianSellkeNoise, cls::Int, lo::Int)::Int
    lo >= 1 || return 0
    if noise.n_founders > 0
        if cls == 0
            return lo <= noise.n_founders ? lo : 0
        elseif cls < 20000
            lo <= noise.class_stride || return 0
            slot = noise.n_founders + (cls - 1) * noise.class_stride + lo
            return slot <= noise.n_agents ? slot : 0
        else
            return 0
        end
    else
        # Legacy 3-arg constructor: interleave founders (odd) and secondary cases (even) injectively
        if cls == 0
            return 2 * lo - 1
        elseif cls < 20000
            lo <= noise.class_stride || return 0
            return 2 * ((cls - 1) * noise.class_stride + lo)
        else
            return 0
        end
    end
end

@inline function _gaussian_coord(noise::GaussianSellkeNoise, lane::UInt64,
                                 entity_id::Integer, sub_id::Integer, step::Integer)::Int
    D = length(noise.z)
    D == 0 && return 0
    lo = Int(UInt64(entity_id) & 0x0000_ffff_ffff_ffff)
    cls = Int(UInt64(entity_id) >> 48)
    s = Int(step)
    sub = Int(sub_id)
    if lane == LANE_Q_ORD
        cls == 0 || return 0
        (lo >= 1 && sub >= 0 && s >= 1 && s <= noise.class_stride && sub < noise.n_groups_per_class) || return 0
        idx = ((lo - 1) * noise.n_groups_per_class + sub) * noise.class_stride + s
        return (1 <= idx <= min(noise.n_thresh, D)) ? idx : 0
    elseif lane == LANE_Q_IND
        cls == 0 || return 0
        if noise.n_classes == 1 && noise.n_groups_per_class == 1 && sub == 0
            k = (s > 1 && lo <= 1) ? s : (lo >= 1 ? lo : s)
            return (1 <= k <= min(noise.n_thresh, D)) ? k : 0
        else
            (lo >= 1 && sub >= 0 && s >= 1 && s <= noise.class_stride && sub < noise.n_groups_per_class) || return 0
            idx = ((lo - 1) * noise.n_groups_per_class + sub) * noise.class_stride + s
            return (1 <= idx <= min(noise.n_thresh, D)) ? idx : 0
        end
    elseif lane == LANE_DWELL
        s >= 1 || return 0
        agent_slot = _gaussian_agent_slot(noise, cls, lo)
        agent_slot <= 0 && return 0
        sub_idx = if sub == 0
            0
        elseif sub >= 1000
            ext_i = sub - 1000
            (1 <= ext_i <= noise.n_sub_ext) ? (noise.n_sub_comp + ext_i) : -1
        elseif 1 <= sub <= noise.n_sub_comp
            sub
        else
            -1
        end
        sub_idx < 0 && return 0
        stage_idx = s - 1
        stage_idx < noise.n_stages || return 0
        stride = noise.n_agents
        if noise.n_founders == 0
            # Legacy 3-arg interleaving: keep sub_idx/stage_idx disjoint from interleaved agent_slot
            stride = max(noise.n_agents, 2 * noise.class_stride)
        end
        # R25-H12: Require agent_slot <= stride so legacy founders never alias into higher sub-clock slots
        agent_slot <= stride || return 0
        k = agent_slot + stride * (stage_idx + noise.n_stages * sub_idx)
        if 1 <= k <= noise.n_dwell
            pos = noise.n_thresh + k
            return pos <= D ? pos : 0
        end
        return 0
    elseif lane == LANE_BRANCH && noise.n_branch > 0
        s >= 1 || return 0
        sub_b = (0 <= sub <= 3) ? sub : -1
        sub_b >= 0 || return 0
        agent_slot = _gaussian_agent_slot(noise, cls, lo)
        (1 <= agent_slot <= noise.n_agents && s <= noise.n_stages) || return 0
        k = agent_slot + noise.n_agents * ((s - 1) + noise.n_stages * sub_b)
        if 1 <= k <= noise.n_branch
            pos = noise.n_thresh + noise.n_dwell + k
            return pos <= D ? pos : 0
        end
        return 0
    else
        # Do not use collision-prone modulo hashing for exact inference coordinates
        return 0
    end
end

const _LANE_NAMES = Dict{UInt64, Symbol}(
    LANE_Q_ORD => :q_ord,
    LANE_PERM => :perm,
    LANE_Q_IND => :q_ind,
    LANE_DWELL => :dwell,
    LANE_BRANCH => :branch,
    LANE_INIT => :init,
    LANE_REENTRY => :reentry,
    LANE_CHANNEL => :channel,
    LANE_DONOR => :donor,
    LANE_NULL => :null,
    LANE_HET_SUS => :het_sus,
    LANE_HET_INF => :het_inf,
    LANE_THRESH => :thresh,
    LANE_CARRY => :carry,
    LANE_PULSE => :pulse,
)

struct _CensusNoiseWrapper <: AbstractSellkeNoise
    inner::GaussianSellkeNoise
    unmapped_lanes::Set{UInt64}
    coord_map::Dict{Int, Tuple{UInt64, UInt64, UInt64, Int}}
    collisions::Vector{Tuple{Int, Tuple{UInt64, UInt64, UInt64, Int}, Tuple{UInt64, UInt64, UInt64, Int}}}
end

_CensusNoiseWrapper(gn::GaussianSellkeNoise) =
    _CensusNoiseWrapper(gn, Set{UInt64}(), Dict{Int, Tuple{UInt64, UInt64, UInt64, Int}}(),
                        Tuple{Int, Tuple{UInt64, UInt64, UInt64, Int}, Tuple{UInt64, UInt64, UInt64, Int}}[])

@inline _noise_seed(w::_CensusNoiseWrapper)::UInt64 = _noise_seed(w.inner)
@inline _noise_replicate(w::_CensusNoiseWrapper)::UInt64 = _noise_replicate(w.inner)
next_replicate(w::_CensusNoiseWrapper, rep::Integer) =
    _CensusNoiseWrapper(next_replicate(w.inner, rep), w.unmapped_lanes, w.coord_map, w.collisions)

@inline function _record_census!(w::_CensusNoiseWrapper, lane::UInt64,
                                 entity_id::Integer, sub_id::Integer, step::Integer)::Int
    idx = _gaussian_coord(w.inner, lane, entity_id, sub_id, step)
    key = (lane, UInt64(entity_id), UInt64(sub_id), Int(step))
    if idx <= 0
        push!(w.unmapped_lanes, lane)
    else
        prev = get(w.coord_map, idx, nothing)
        if prev === nothing
            w.coord_map[idx] = key
        elseif prev != key
            push!(w.collisions, (idx, prev, key))
        end
    end
    return idx
end

@inline function philox_word(w::_CensusNoiseWrapper, lane::UInt64,
                             entity_id::UInt64, sub_id::UInt64, step::Integer)::UInt64
    push!(w.unmapped_lanes, lane)
    return philox_word(w.inner, lane, entity_id, sub_id, step)
end

@inline function draw_uniform(w::_CensusNoiseWrapper, lane::UInt64,
                              entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    idx = _record_census!(w, lane, entity_id, sub_id, step)
    if idx > 0
        return _std_norm_cdf(@inbounds w.inner.z[idx])
    end
    return draw_uniform(w.inner.fallback, lane, entity_id, sub_id, step)
end

@inline function draw_exp(w::_CensusNoiseWrapper, lane::UInt64,
                          entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    idx = _record_census!(w, lane, entity_id, sub_id, step)
    if idx > 0
        return _std_norm_neglogccdf(@inbounds w.inner.z[idx])
    end
    return draw_exp(w.inner.fallback, lane, entity_id, sub_id, step)
end

function _validate_no_noise_override_kwargs(kwargs, fname::String)
    for bad in (:noise, :seed, :replicate)
        if haskey(kwargs, bad)
            throw(ArgumentError("`$fname` manages the latent noise tape internally and does not accept forwarded keyword `:$bad` in `kwargs...`."))
        end
    end
    return nothing
end

function _validate_gaussian_lane_census!(prob::SellkeProblem, resolved_alg, dims::NamedTuple,
                                         seed::Integer;
                                         allow_frozen_fallback::Bool = false,
                                         kwargs...)
    _validate_no_noise_override_kwargs(kwargs, "GaussianSellkeNoise inference")
    # Always require a well-mixed noise-tape-consuming Sellke solver compatible with GaussianSellkeNoise layout
    if !(resolved_alg isa Union{SellkeOrderStat, SellkeIndividual, SellkeHybrid, SellkeDiscrete})
        throw(ArgumentError("GaussianSellkeNoise inference requires a well-mixed noise-tape Sellke solver (`SellkeOrderStat`, `SellkeIndividual`, `SellkeHybrid`, or well-mixed `SellkeDiscrete`); got `$(typeof(resolved_alg))`, which is incompatible with the Gaussian latent tape layout."))
    end
    if resolved_alg isa SellkeDiscrete && !(resolved_alg.contact === nothing || resolved_alg.contact isa WellMixed)
        throw(ArgumentError("GaussianSellkeNoise inference does not support structured-contact `SellkeDiscrete(contact = ...)` (node-indexed 1..N thresholds and donor lanes are incompatible with well-mixed Gaussian coordinates)."))
    end
    allow_frozen_fallback && return nothing
    sc = prob.report.structural
    ad = sc.adapted

    # Static structural checks catch unmapped lanes even if a dry run dies out early
    sus_dists, inf_dists = _get_cached_het_dists(prob.report)
    if any(!isnothing, sus_dists) || any(!isnothing, inf_dists)
        throw(ArgumentError("GaussianSellkeNoise inference does not map individual heterogeneity lanes (`:het_sus` / `:het_inf`); leaving them frozen would condition the posterior on a single trait draw. Pass `allow_frozen_fallback = true` only if you intentionally want conditional inference."))
    end
    if !isempty(_compile_driven_thresholds(prob.report))
        throw(ArgumentError("GaussianSellkeNoise inference does not map custom `[threshold]` lanes (`:thresh`). Pass `allow_frozen_fallback = true` to override."))
    end
    if any(r -> sc.reaction_kinds[r] === :entry, prob.report.active_reactions)
        throw(ArgumentError("GaussianSellkeNoise inference does not map open-population `:entry` arrival lanes (`:channel`) or unbounded birth slots. Pass `allow_frozen_fallback = true` to override."))
    end
    if prob.initial_condition !== :fresh
        throw(ArgumentError("GaussianSellkeNoise inference requires `initial_condition = :fresh` (`:init` lane is not mapped). Pass `allow_frozen_fallback = true` to override."))
    end
    # Reject StatePulse (:pulse) and carry_autonomous (:carry) interventions statically
    alg_ivs = resolved_alg isa SellkeHybrid ? resolved_alg.interventions : ScheduledIntervention[]
    compiled_ivs = _resolve_problem_interventions(prob, alg_ivs)
    for iv in compiled_ivs
        if !isempty(iv.state_pulses)
            throw(ArgumentError("GaussianSellkeNoise inference does not map state-pulse intervention lane `:pulse` (`transfer_pop` / `pulse_pop`). Pass `allow_frozen_fallback = true` only if you intentionally want conditional inference."))
        end
        if iv.carry_autonomous
            throw(ArgumentError("GaussianSellkeNoise inference does not map autonomous quantile-carry lane `:carry` (`carry_autonomous = true`). Pass `allow_frozen_fallback = true` only if you intentionally want conditional inference."))
        end
    end
    # Reject SIRS / re-entry into driven species (unmapped LANE_REENTRY / unbounded agent slots)
    driven_set = Set(sc.driven)
    for r in prob.report.active_reactions
        d = sc.reaction_dests[r]
        if d !== nothing && (d in driven_set)
            s = sc.reaction_sources[r]
            if s !== d
                throw(ArgumentError("GaussianSellkeNoise inference does not support re-entry into driven species `:$(ad.species_names[d])` (unmapped `:reentry` lane / unbounded episodes). Pass `allow_frozen_fallback = true` to override."))
            end
        end
    end
    if _has_susceptibility_kernels(ad)
        throw(ArgumentError("GaussianSellkeNoise inference does not support `@susceptibility` waning models (`SellkeWaning`)."))
    end
    if get(kwargs, :save_transmission_tree, false) === true
        throw(ArgumentError("GaussianSellkeNoise inference does not map `:donor` transmission-tree sampling; omit `save_transmission_tree = true` (or pass `allow_frozen_fallback = true`)."))
    end

    # Dynamic dry-run census verifying every actually consumed draw is mapped and pairwise distinct
    D = dims.total_dim
    gn0 = GaussianSellkeNoise(zeros(Float64, D), dims; fallback = SellkeNoise(seed, 1))
    wrapper = _CensusNoiseWrapper(gn0)
    SciMLBase.solve(prob, resolved_alg; noise = wrapper, kwargs...)
    if !isempty(wrapper.collisions)
        idx, k1, k2 = first(wrapper.collisions)
        throw(ArgumentError("GaussianSellkeNoise coordinate collision at index $idx between $k1 and $k2."))
    end
    if !isempty(wrapper.unmapped_lanes)
        names = sort!(Symbol[get(_LANE_NAMES, l, Symbol("lane_", l)) for l in wrapper.unmapped_lanes])
        throw(ArgumentError("GaussianSellkeNoise inference encountered unmapped/out-of-range noise lane(s) $names (would stay frozen at a fixed fallback draw). Use a closed homogeneous model or pass `allow_frozen_fallback = true` to explicitly opt into conditional inference."))
    end
    return nothing
end

@inline function philox_word(noise::GaussianSellkeNoise, lane::UInt64,
                             entity_id::UInt64, sub_id::UInt64, step::Integer)::UInt64
    if noise.strict
        lname = get(_LANE_NAMES, lane, Symbol("lane_", lane))
        throw(ArgumentError("GaussianSellkeNoise (strict=true) encountered unmapped Philox lane `:$lname` (entity=$entity_id, sub=$sub_id, step=$step). Pass `allow_frozen_fallback = true` to explicitly opt into conditional inference."))
    end
    return philox_word(noise.fallback, lane, entity_id, sub_id, step)
end

@inline function draw_uniform(noise::GaussianSellkeNoise, lane::UInt64,
                              entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    idx = _gaussian_coord(noise, lane, entity_id, sub_id, step)
    if idx > 0
        return _std_norm_cdf(@inbounds noise.z[idx])
    end
    if noise.strict
        lname = get(_LANE_NAMES, lane, Symbol("lane_", lane))
        throw(ArgumentError("GaussianSellkeNoise (strict=true) encountered unmapped/out-of-range uniform draw on lane `:$lname` (entity=$entity_id, sub=$sub_id, step=$step, D=$(length(noise.z))). Increase `latent_dim` or pass `allow_frozen_fallback = true`."))
    end
    return draw_uniform(noise.fallback, lane, entity_id, sub_id, step)
end

@inline function draw_exp(noise::GaussianSellkeNoise, lane::UInt64,
                          entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    idx = _gaussian_coord(noise, lane, entity_id, sub_id, step)
    if idx > 0
        return _std_norm_neglogccdf(@inbounds noise.z[idx])
    end
    if noise.strict
        lname = get(_LANE_NAMES, lane, Symbol("lane_", lane))
        throw(ArgumentError("GaussianSellkeNoise (strict=true) encountered unmapped/out-of-range exponential draw on lane `:$lname` (entity=$entity_id, sub=$sub_id, step=$step, D=$(length(noise.z))). Increase `latent_dim` or pass `allow_frozen_fallback = true`."))
    end
    return draw_exp(noise.fallback, lane, entity_id, sub_id, step)
end

@inline function draw_dwell(noise::GaussianSellkeNoise, d::Exponential,
                            entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    return Float64(Distributions.scale(d)) * draw_exp(noise, LANE_DWELL, entity_id, sub_id, step)
end

# ---------------------------------------------------------------------------
# Result Container & Diagnostics
# ---------------------------------------------------------------------------

"""
    NCPInferenceResult

Posterior output of [`ncp_elliptical_slice`](@ref) or [`ncp_smc`](@ref):
- `param_names`: inferred parameter symbols
- `samples`: `(n_samples × n_params)` matrix of posterior draws
- `logliks`, `logpriors`: log-likelihood and log-prior at each stored draw
- `param_means`, `param_sds`, `param_ci95`: posterior summaries per parameter
- `ess_per_param`: effective sample size per parameter (autocorrelation-adjusted for MCMC,
  importance ESS for SMC)
- `accept_rate`: parameter-proposal acceptance rate
- `mean_ess_evals`: average likelihood evaluations per Elliptical Slice Sampling step
- `method`: `:ncp_ess` or `:ncp_smc`
- `log_evidence`: consistent log marginal likelihood estimate (`NaN` for `:ncp_ess`, finite for `:ncp_smc`)
- `temperatures`: adaptive tempering schedule (`Float64[]` for `:ncp_ess`)
"""
struct NCPInferenceResult
    param_names::Vector{Symbol}
    samples::Matrix{Float64}
    logliks::Vector{Float64}
    logpriors::Vector{Float64}
    param_means::Dict{Symbol, Float64}
    param_sds::Dict{Symbol, Float64}
    param_ci95::Dict{Symbol, Tuple{Float64, Float64}}
    ess_per_param::Dict{Symbol, Float64}
    accept_rate::Float64
    mean_ess_evals::Float64
    method::Symbol
    log_evidence::Float64
    temperatures::Vector{Float64}
end

function Base.show(io::IO, r::NCPInferenceResult)
    ev_str = isfinite(r.log_evidence) ? ", logZ=$(round(r.log_evidence; digits=3))" : ""
    println(io, "NCPInferenceResult (method=:$(r.method), draws=$(size(r.samples, 1)), accept=$(round(100*r.accept_rate; digits=1))%$ev_str)")
    for p in r.param_names
        ci = r.param_ci95[p]
        println(io, "  $(rpad(string(p), 10)): mean = $(round(r.param_means[p]; digits=4)) ± $(round(r.param_sds[p]; digits=4)),  95% CI = [$(round(ci[1]; digits=4)), $(round(ci[2]; digits=4))],  ESS = $(round(r.ess_per_param[p]; digits=1))")
    end
end

# Geyer (1992) Initial Monotone Sequence Estimator (IMSE) for MCMC effective sample size
function _mcmc_ess(x::AbstractVector{Float64})::Float64
    n = length(x)
    n < 4 && return Float64(n)
    # R25-M55: Scale chain by max_abs before computing scale-invariant variance & autocorrelations
    max_x = maximum(abs, x)
    max_x == 0.0 && return 0.0
    isfinite(max_x) || return NaN
    m = sum(xi / max_x for xi in x) / n
    z = Float64[xi / max_x - m for xi in x]
    max_z = maximum(abs, z)
    max_z == 0.0 && return 0.0
    if max_z != 1.0
        @inbounds for i in 1:n
            z[i] /= max_z
        end
    end
    v = sum(zi * zi for zi in z) / n
    v <= 0.0 && return 0.0
    max_pairs = (n - 2) ÷ 4
    max_pairs < 1 && return Float64(n)
    @inline function _acorr(lag::Int)::Float64
        lag == 0 && return 1.0
        acc = 0.0
        @inbounds for i in 1:(n - lag)
            acc += z[i] * z[i + lag]
        end
        return (acc / n) / v
    end
    gamma_prev = _acorr(0) + _acorr(1)
    gamma_prev <= 0.0 && return Float64(n)
    gamma_sum = gamma_prev
    for k in 1:max_pairs
        gk = _acorr(2 * k) + _acorr(2 * k + 1)
        gk <= 0.0 && break
        gk = min(gk, gamma_prev)
        gamma_sum += gk
        gamma_prev = gk
    end
    tau = max(1.0, -1.0 + 2.0 * gamma_sum)
    return clamp(n / tau, 1.0, Float64(n))
end

@inline function _safe_mean_sd(xs)::Tuple{Float64, Float64}
    n = length(xs)
    n == 0 && return (NaN, NaN)
    inv_n = inv(Float64(n))
    μ = 0.0
    @inbounds for x in xs
        μ += Float64(x) * inv_n
    end
    isfinite(μ) || return (μ, NaN)
    n == 1 && return (μ, 0.0)
    max_d = 0.0
    @inbounds for x in xs
        d = abs(Float64(x) - μ)
        isnan(d) && return (μ, NaN)
        d > max_d && (max_d = d)
    end
    max_d == 0.0 && return (μ, 0.0)
    if !isfinite(max_d)
        # All inputs finite (since μ is finite), but |x - μ| overflowed Float64; rescale deviations by 0.5
        μ_half = 0.5 * μ
        max_d_half = 0.0
        @inbounds for x in xs
            d_h = abs(0.5 * Float64(x) - μ_half)
            d_h > max_d_half && (max_d_half = d_h)
        end
        acc_h = 0.0
        @inbounds for x in xs
            r = (0.5 * Float64(x) - μ_half) / max_d_half
            acc_h += r * r
        end
        return (μ, 2.0 * (max_d_half * sqrt(acc_h / (n - 1))))
    end
    acc = 0.0
    @inbounds for x in xs
        r = (Float64(x) - μ) / max_d
        acc += r * r
    end
    return (μ, max_d * sqrt(acc / (n - 1)))
end

function _summarize_ncp(param_names::Vector{Symbol}, samples::Matrix{Float64},
                        logliks::Vector{Float64}, logpriors::Vector{Float64},
                        accept_rate::Float64, mean_ess_evals::Float64,
                        method::Symbol, log_evidence::Float64,
                        temperatures::Vector{Float64},
                        ess_override::Union{Nothing, Float64} = nothing)::NCPInferenceResult
    ns, np = size(samples)
    means = Dict{Symbol, Float64}()
    sds = Dict{Symbol, Float64}()
    cis = Dict{Symbol, Tuple{Float64, Float64}}()
    ess_d = Dict{Symbol, Float64}()
    lo_i = max(1, round(Int, 0.025 * ns))
    hi_i = min(ns, round(Int, 0.975 * ns))
    for j in 1:np
        col = vec(samples[:, j])
        μ, sd = _safe_mean_sd(col)
        sc = sort(col)
        p = param_names[j]
        means[p] = μ
        sds[p] = sd
        cis[p] = (sc[lo_i], sc[hi_i])
        ess_d[p] = ess_override === nothing ? _mcmc_ess(col) : ess_override
    end
    return NCPInferenceResult(param_names, samples, logliks, logpriors,
                              means, sds, cis, ess_d, accept_rate, mean_ess_evals,
                              method, log_evidence, temperatures)
end

# ---------------------------------------------------------------------------
# Unconstrained Parameter Bijections (Respecting Prior Support Automatically)
# ---------------------------------------------------------------------------

struct _PriorBijection
    lo::Float64
    hi::Float64
end

function _make_bijection(d::UnivariateDistribution)::_PriorBijection
    if !(d isa ContinuousUnivariateDistribution)
        throw(ArgumentError("Sellke NCP/SMC/ASIS inference requires continuous univariate parameter priors (`ContinuousUnivariateDistribution`); got `$(typeof(d))`."))
    end
    lo = Float64(Distributions.minimum(d))
    hi = Float64(Distributions.maximum(d))
    if _dist_has_atoms(d)
        throw(ArgumentError("Sellke NCP/SMC/ASIS continuous parameter bijections do not support priors with discrete point masses (e.g. `Censored`, `Dirac`, or atomic mixtures); got `$(typeof(d))`."))
    end
    return _PriorBijection(lo, hi)
end

@inline function _to_unconstrained(b::_PriorBijection, x::Float64)::Float64
    if isfinite(b.lo) && isfinite(b.hi)
        dx_lo = x - b.lo
        dx_hi = b.hi - x
        if !isfinite(dx_lo) || !isfinite(dx_hi)
            dx_lo = 0.5 * x - 0.5 * b.lo
            dx_hi = 0.5 * b.hi - 0.5 * x
        end
        dx_lo = dx_lo > 0.0 ? dx_lo : nextfloat(0.0)
        dx_hi = dx_hi > 0.0 ? dx_hi : nextfloat(0.0)
        return log(dx_lo) - log(dx_hi)
    elseif isfinite(b.lo)
        dx = x - b.lo
        if !isfinite(dx)
            dx_h = 0.5 * x - 0.5 * b.lo
            return log(dx_h > 0.0 ? dx_h : nextfloat(0.0)) + log(2.0)
        end
        return log(dx > 0.0 ? dx : nextfloat(0.0))
    elseif isfinite(b.hi)
        dx = b.hi - x
        if !isfinite(dx)
            dx_h = 0.5 * b.hi - 0.5 * x
            return log(dx_h > 0.0 ? dx_h : nextfloat(0.0)) + log(2.0)
        end
        return log(dx > 0.0 ? dx : nextfloat(0.0))
    else
        return x
    end
end

function _prior_init_point(d::UnivariateDistribution)::Float64
    lo = Float64(Distributions.minimum(d))
    hi = Float64(Distributions.maximum(d))
    _valid_pt(x::Float64) = isfinite(x) && x > lo && x < hi && isfinite(Float64(Distributions.logpdf(d, x)))
    m = _dist_mean_safe(d)
    _valid_pt(m) && return m
    q = try Float64(Distributions.quantile(d, 0.5)) catch; NaN end
    _valid_pt(q) && return q
    if d isa Distributions.MixtureModel
        comps = Distributions.components(d)
        ps = Distributions.probs(d)
        ord = sortperm(collect(ps); rev = true)
        for ci in ord
            ps[ci] > 0.0 || continue
            xc = _prior_init_point(comps[ci])
            _valid_pt(xc) && return xc
        end
    end
    for u in (0.25, 0.75, 0.1, 0.9, 0.37, 0.63)
        qu = try Float64(Distributions.quantile(d, u)) catch; NaN end
        _valid_pt(qu) && return qu
    end
    return (isfinite(lo) && isfinite(hi)) ? 0.5 * (lo + hi) : (isfinite(lo) ? lo + 1.0 : (isfinite(hi) ? hi - 1.0 : 0.0))
end

# Build a reference problem with inferred parameters set to interior prior values
# so zero-rate Pass-2 pruning on the base problem never shrinks latent dimensions or census validation.
function _make_prior_ref_prob(prob::SellkeProblem, p_names::Vector{Symbol},
                              p_dists::Vector{UnivariateDistribution})::SellkeProblem
    p_ref = Pair{Symbol, Float64}[]
    for j in eachindex(p_names)
        v = _prior_init_point(p_dists[j])
        if v == 0.0
            v2 = try Float64(Distributions.quantile(p_dists[j], 0.73)) catch; NaN end
            if isfinite(v2) && v2 != 0.0 && isfinite(Float64(Distributions.logpdf(p_dists[j], v2)))
                v = v2
            end
        end
        push!(p_ref, p_names[j] => v)
    end
    return SciMLBase.remake(prob; p = p_ref)
end

@inline function _from_unconstrained(b::_PriorBijection, η::Float64)::Tuple{Float64, Float64}
    # Returns (x, log|dx/dη|)
    if isfinite(b.lo) && isfinite(b.hi)
        span = b.hi - b.lo
        log_span = isfinite(span) ? log(span) : (log(0.5 * b.hi - 0.5 * b.lo) + log(2.0))
        if η >= 0.0
            e = exp(-η)
            w_lo = e / (1.0 + e)
            w_hi = 1.0 / (1.0 + e)
            # R25-M21: Avoid logistic-weight underflow before multiplying wide span (e.g. [0, 1e308])
            x = if isfinite(span)
                dx = e < 1e-100 ? exp(log_span - η - log1p(e)) : (span * w_lo)
                b.hi - dx
            else
                w_lo * b.lo + w_hi * b.hi
            end
            log_jac = log_span - η - 2.0 * log1p(e)
            return (x, log_jac)
        else
            e = exp(η)
            w_hi = e / (1.0 + e)
            w_lo = 1.0 / (1.0 + e)
            x = if isfinite(span)
                dx = e < 1e-100 ? exp(log_span + η - log1p(e)) : (span * w_hi)
                b.lo + dx
            else
                w_lo * b.lo + w_hi * b.hi
            end
            log_jac = log_span + η - 2.0 * log1p(e)
            return (x, log_jac)
        end
    elseif isfinite(b.lo)
        # R24-M17: Round-trip wide-span η > log(floatmax) where b.lo < 0 and x = b.lo + exp(η) is still finite
        e = exp(η)
        if isfinite(e)
            x = b.lo + e
            return isfinite(x) ? (x, η) : (Inf, -Inf)
        end
        e_half = exp(η - log(2.0))
        if isfinite(e_half)
            x_half = 0.5 * b.lo + e_half
            if isfinite(x_half) && abs(x_half) <= 0.5 * floatmax(Float64)
                x = 2.0 * x_half
                return isfinite(x) ? (x, η) : (Inf, -Inf)
            end
        end
        return (Inf, -Inf)
    elseif isfinite(b.hi)
        e = exp(η)
        if isfinite(e)
            x = b.hi - e
            return isfinite(x) ? (x, η) : (-Inf, -Inf)
        end
        e_half = exp(η - log(2.0))
        if isfinite(e_half)
            x_half = 0.5 * b.hi - e_half
            if isfinite(x_half) && abs(x_half) <= 0.5 * floatmax(Float64)
                x = 2.0 * x_half
                return isfinite(x) ? (x, η) : (-Inf, -Inf)
            end
        end
        return (-Inf, -Inf)
    else
        return (η, 0.0)
    end
end

# Single Elliptical Slice Sampling (Murray, Adams & MacKay 2010) move on z ~ N(0, I)
function _ess_step!(z::Vector{Float64}, cur_ll::Float64, eval_ll_z::Function,
                    rng::AbstractRNG; max_shrink::Int = 60)::Tuple{Float64, Int}
    D = length(z)
    ν = randn(rng, D)
    # R25-H11: Compare (ll_prop - cur_ll) > log_u directly so huge constant likelihood shifts never round cur_ll + log_u == cur_ll
    log_u = log(rand(rng))
    α = 2.0 * π * rand(rng)
    α_min = α - 2.0 * π
    α_max = α
    z_prop = Vector{Float64}(undef, D)
    evals = 0
    for _ in 1:max_shrink
        ca = cos(α); sa = sin(α)
        @inbounds for d in 1:D
            z_prop[d] = z[d] * ca + ν[d] * sa
        end
        ll_prop = Float64(eval_ll_z(z_prop))
        evals += 1
        if isfinite(ll_prop) && (ll_prop - cur_ll) > log_u
            copyto!(z, z_prop)
            return (ll_prop, evals)
        end
        if α < 0.0
            α_min = α
        else
            α_max = α
        end
        α = α_min + rand(rng) * (α_max - α_min)
        if abs(α_max - α_min) < 1e-12
            return (cur_ll, evals)
        end
    end
    return (cur_ll, evals)
end

# Build observation log-likelihood evaluator from either AbstractObservationModel or custom fn
function _make_obs_ll_fn(obs_model::AbstractObservationModel, y_obs::AbstractVector{<:Real},
                         obs_times::AbstractVector{<:Real};
                         species = nothing, mode::Symbol = :incidence)
    ts = Float64.(collect(obs_times))
    ys = Float64.(collect(y_obs))
    return function (sol::SellkeSolution)
        ll = observation_loglikelihood(obs_model, sol, ys; times = ts, species = species, mode = mode)
        return isfinite(ll) ? Float64(ll) : -Inf
    end
end

# ---------------------------------------------------------------------------
# 1. Non-Centered Sellke Elliptical Slice Sampling (ncp_elliptical_slice)
# ---------------------------------------------------------------------------

# R27-M8: Overflow-safe Metropolis-Hastings log acceptance ratio permitting +Inf from valid finite improvements
@inline function _safe_mh_log_alpha(ll_prop::Float64, ll_cur::Float64,
                                    lp_prop::Float64, lp_cur::Float64,
                                    lj_prop::Float64, lj_cur::Float64;
                                    γ::Float64 = 1.0,
                                    extra_prop::Float64 = 0.0,
                                    extra_cur::Float64 = 0.0)::Float64
    (isnan(ll_prop) || isnan(lp_prop) || isnan(lj_prop) || isnan(extra_prop)) && return NaN
    (ll_prop == -Inf || lp_prop == -Inf || lj_prop == -Inf || extra_prop == -Inf) && return -Inf
    log_α = γ * (ll_prop - ll_cur) + (extra_prop - extra_cur) + (lp_prop - lp_cur) + (lj_prop - lj_cur)
    if isfinite(ll_prop) && isfinite(ll_cur) && isfinite(lp_prop) &&
       isfinite(lp_cur) && isfinite(lj_prop) && isfinite(lj_cur) &&
       isfinite(extra_prop) && isfinite(extra_cur) && isfinite(γ)
        m_scale = max(abs(γ) * max(abs(ll_prop), abs(ll_cur)),
                      abs(extra_prop), abs(extra_cur),
                      abs(lp_prop), abs(lp_cur),
                      abs(lj_prop), abs(lj_cur))
        if !isfinite(log_α) || !isfinite(m_scale) || m_scale > 1e6 * max(1.0, abs(log_α))
            if !isfinite(m_scale) || m_scale > 1e50 * max(1.0, abs(log_α))
                return setprecision(BigFloat, 2200) do
                    Float64(BigFloat(γ) * (BigFloat(ll_prop) - BigFloat(ll_cur)) +
                            (BigFloat(extra_prop) - BigFloat(extra_cur)) +
                            (BigFloat(lp_prop) - BigFloat(lp_cur)) +
                            (BigFloat(lj_prop) - BigFloat(lj_cur)))
                end
            else
                return Float64(BigFloat(γ) * (BigFloat(ll_prop) - BigFloat(ll_cur)) +
                               (BigFloat(extra_prop) - BigFloat(extra_cur)) +
                               (BigFloat(lp_prop) - BigFloat(lp_cur)) +
                               (BigFloat(lj_prop) - BigFloat(lj_cur)))
            end
        end
    end
    return log_α
end

"""
    ncp_elliptical_slice(prob::SellkeProblem, priors, loglik_fn;
                         alg = SellkeAuto(), n_samples = 400, burnin = 150,
                         thin = 1, proposal_scale = 0.25, latent_dim = :auto,
                         seed = 1, init_params = nothing, kwargs...) -> NCPInferenceResult

    ncp_elliptical_slice(prob::SellkeProblem, priors,
                         obs_model::AbstractObservationModel,
                         y_obs::AbstractVector{<:Real},
                         obs_times::AbstractVector{<:Real};
                         species = nothing, mode = :incidence, kwargs...) -> NCPInferenceResult

Bayesian inference for partially observed (and possibly non-Markovian) stochastic
epidemics using **Non-Centered Sellke Elliptical Slice Sampling (NCP-ESS)**:
1. Updates all latent thresholds and dwell times jointly via tuning-free
   Murray–Adams–MacKay (2010) Elliptical Slice Sampling in Gaussian Sellke coordinates `z`.
2. Updates model parameters `θ` via adaptive random-walk Metropolis on unconstrained
   prior-bijected coordinates while holding `z` **fixed** (exploiting Sellke coupling so
   proposals move smoothly without centered DA-MCMC degeneracy).
"""
function ncp_elliptical_slice(prob::SellkeProblem,
                              priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                              loglik_fn::Function;
                              alg = SellkeAuto(),
                              n_samples::Integer = 400,
                              burnin::Integer = 150,
                              thin::Integer = 1,
                              proposal_scale::Real = 0.25,
                              latent_dim = :auto,
                              seed::Integer = 1,
                              init_params = nothing,
                              allow_frozen_fallback::Bool = false,
                              kwargs...)::NCPInferenceResult
    ns = Int(n_samples)
    nb = Int(burnin)
    th = max(1, Int(thin))
    np = length(priors)
    (ns >= 4 && nb >= 0 && np >= 1) ||
        throw(ArgumentError("ncp_elliptical_slice requires n_samples >= 4, burnin >= 0, and >= 1 prior."))

    p_names = Symbol[first(pr) for pr in priors]
    allunique(p_names) || throw(ArgumentError("Duplicate parameter name(s) in `priors`: $p_names."))
    p_dists = UnivariateDistribution[last(pr) for pr in priors]
    bijs = [_make_bijection(d) for d in p_dists]
    resolved_alg = _select_coupled_alg(prob, alg)
    rng = Random.Xoshiro((seed % UInt64) ⊻ 0x9e3779b97f4a7c15)

    prob_ref = _make_prior_ref_prob(prob, p_names, p_dists)
    dims = if latent_dim === :auto
        gaussian_noise_dim(prob_ref)
    elseif latent_dim isa NamedTuple
        latent_dim
    else
        d_int = Int(latent_dim)
        (n_thresh = d_int ÷ 2, n_dwell = d_int - d_int ÷ 2, total_dim = d_int)
    end
    _validate_gaussian_lane_census!(prob_ref, resolved_alg, dims, seed;
                                    allow_frozen_fallback = allow_frozen_fallback, kwargs...)
    D = dims.total_dim
    fb_noise = SellkeNoise(seed, 1)

    p_pairs = Vector{Pair{Symbol, Float64}}(undef, np)
    @inline function eval_ll(θ::Vector{Float64}, z::Vector{Float64})::Float64
        for j in 1:np
            p_pairs[j] = p_names[j] => θ[j]
        end
        pr = SciMLBase.remake(prob; p = p_pairs)
        gn = GaussianSellkeNoise(z, dims; fallback = fb_noise, strict = !allow_frozen_fallback)
        sol = SciMLBase.solve(pr, resolved_alg; noise = gn, kwargs...)
        if sol.retcode !== SciMLBase.ReturnCode.Success
            throw(ErrorException("ncp_elliptical_slice: simulation terminated early with retcode $(sol.retcode); increase `maxevents` or check parameter priors."))
        end
        ll = Float64(loglik_fn(sol))
        return isfinite(ll) ? ll : -Inf
    end

    @inline function eval_logprior_and_jac(η::Vector{Float64})::Tuple{Vector{Float64}, Float64, Float64}
        θ = Vector{Float64}(undef, np)
        lp = 0.0
        lj = 0.0
        for j in 1:np
            xj, jval = _from_unconstrained(bijs[j], η[j])
            θ[j] = xj
            lp += Float64(Distributions.logpdf(p_dists[j], xj))
            lj += jval
        end
        return (θ, lp, lj)
    end

    # Initialize (θ, z) at a finite-likelihood point (draw from prior if needed)
    θ_cur = if init_params !== nothing
        Float64[Float64(init_params[j]) for j in 1:np]
    else
        Float64[_prior_init_point(p_dists[j]) for j in 1:np]
    end
    η_cur = Float64[_to_unconstrained(bijs[j], θ_cur[j]) for j in 1:np]
    z_cur = randn(rng, D)
    θ_cur, lp_cur, lj_cur = eval_logprior_and_jac(η_cur)
    ll_cur = eval_ll(θ_cur, z_cur)
    for _ in 1:500
        isfinite(ll_cur) && isfinite(lp_cur) && break
        for j in 1:np
            θ_cur[j] = Float64(rand(rng, p_dists[j]))
            η_cur[j] = _to_unconstrained(bijs[j], θ_cur[j])
        end
        z_cur = randn(rng, D)
        θ_cur, lp_cur, lj_cur = eval_logprior_and_jac(η_cur)
        ll_cur = eval_ll(θ_cur, z_cur)
    end
    isfinite(ll_cur) ||
        throw(ErrorException("ncp_elliptical_slice could not find an initial (θ, z) with finite log-likelihood."))

    total_iters = nb + ns * th
    samples = Matrix{Float64}(undef, ns, np)
    logliks = Vector{Float64}(undef, ns)
    logpriors = Vector{Float64}(undef, ns)

    step_scales = fill(Float64(proposal_scale), np)
    n_acc = 0
    n_prop = 0
    tot_ess_evals = 0
    store_idx = 0

    for it in 1:total_iters
        # 1. Latent Sellke trajectory update via Elliptical Slice Sampling (fixed θ_cur)
        ll_cur, ev_cnt = _ess_step!(z_cur, ll_cur, zp -> eval_ll(θ_cur, zp), rng)
        tot_ess_evals += ev_cnt

        # 2. Non-centered parameter update (fixed z_cur!)
        η_prop = copy(η_cur)
        for j in 1:np
            η_prop[j] += step_scales[j] * randn(rng)
        end
        θ_prop, lp_prop, lj_prop = eval_logprior_and_jac(η_prop)
        n_prop += 1
        accepted = false
        if isfinite(lp_prop)
            ll_prop = eval_ll(θ_prop, z_cur)
            log_α = _safe_mh_log_alpha(ll_prop, ll_cur, lp_prop, lp_cur, lj_prop, lj_cur)
            if isfinite(ll_prop) && !isnan(log_α) && log(rand(rng)) < log_α
                η_cur = η_prop
                θ_cur = θ_prop
                lp_cur = lp_prop
                lj_cur = lj_prop
                ll_cur = ll_prop
                n_acc += 1
                accepted = true
            end
        end

        # Robbins–Monro step-size adaptation during burn-in (targeting ~0.30 acceptance)
        if it <= nb
            γ_ad = 0.05 / (1.0 + 0.05 * it)^0.6
            factor = exp(γ_ad * ((accepted ? 1.0 : 0.0) - 0.30))
            for j in 1:np
                step_scales[j] = clamp(step_scales[j] * factor, 1e-3, 5.0)
            end
        elseif (it - nb) % th == 0
            store_idx += 1
            for j in 1:np
                samples[store_idx, j] = θ_cur[j]
            end
            logliks[store_idx] = ll_cur
            logpriors[store_idx] = lp_cur
        end
    end

    return _summarize_ncp(p_names, samples, logliks, logpriors,
                          n_acc / max(1, n_prop), tot_ess_evals / max(1, total_iters),
                          :ncp_ess, NaN, Float64[])
end

function ncp_elliptical_slice(prob::SellkeProblem,
                              priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                              obs_model::AbstractObservationModel,
                              y_obs::AbstractVector{<:Real},
                              obs_times::AbstractVector{<:Real};
                              species = nothing,
                              mode::Symbol = :incidence,
                              kwargs...)::NCPInferenceResult
    ll_fn = _make_obs_ll_fn(obs_model, y_obs, obs_times; species = species, mode = mode)
    return ncp_elliptical_slice(prob, priors, ll_fn; kwargs...)
end

function _resolve_obs_times(prob::SellkeProblem, obs_model::AbstractObservationModel,
                            obs_data::NamedTuple, y_vec, mode::Symbol)
    if !(obs_model isa PrevalenceSurvey) && mode === :incidence && hasproperty(obs_data, :bin_edges)
        edges = Float64.(collect(obs_data.bin_edges))
        if length(edges) == length(y_vec) + 1
            return edges
        end
    end
    ts = Float64.(collect(obs_data.times))
    if !(obs_model isa PrevalenceSurvey) && mode === :incidence && length(ts) == length(y_vec)
        # Fallback for hand-constructed NamedTuples storing right bin edges without :bin_edges
        t_left = if length(ts) >= 2
            max(prob.tspan[1], 2.0 * ts[1] - ts[2])
        else
            prob.tspan[1]
        end
        return vcat(Float64[t_left], ts)
    end
    return ts
end

function ncp_elliptical_slice(prob::SellkeProblem,
                              priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                              obs_model::AbstractObservationModel,
                              obs_data::NamedTuple;
                              species = nothing,
                              mode::Symbol = :incidence,
                              kwargs...)::NCPInferenceResult
    y_vec = hasproperty(obs_data, :counts) ? obs_data.counts :
            hasproperty(obs_data, :y) ? obs_data.y :
            throw(ArgumentError("obs_data NamedTuple must have a `:counts` (or `:y`) field."))
    ts = _resolve_obs_times(prob, obs_model, obs_data, y_vec, mode)
    return ncp_elliptical_slice(prob, priors, obs_model, y_vec, ts;
                                species = species, mode = mode, kwargs...)
end

# ---------------------------------------------------------------------------
# 2. Adaptively Tempered Non-Centered Sellke SMC (ncp_smc)
# ---------------------------------------------------------------------------

"""
    ncp_smc(prob::SellkeProblem, priors, loglik_fn;
            alg = SellkeAuto(), n_particles = 128, ess_target = 0.5,
            n_rejuv = 2, latent_dim = :auto, seed = 1, kwargs...) -> NCPInferenceResult

    ncp_smc(prob::SellkeProblem, priors,
            obs_model::AbstractObservationModel,
            y_obs::AbstractVector{<:Real},
            obs_times::AbstractVector{<:Real};
            species = nothing, mode = :incidence, kwargs...) -> NCPInferenceResult

Adaptively tempered Sequential Monte Carlo over non-centered Sellke coordinates `(θ, z)`:
- Anneals `p_γ(θ, z) ∝ p(θ) N(z; 0, I_D) L(y | X(θ, z))^γ` from `γ = 0` (exact prior)
  to `γ = 1` (exact posterior), choosing each step `Δγ` by bisection to maintain
  `ESS >= ess_target * n_particles`.
- Rejuvenates particles after systematic resampling via tempered Elliptical Slice
  Sampling (`z`) + diagonal-SD non-centered Metropolis (`θ`).
- Returns a consistent log marginal likelihood estimate `log_evidence` (note: under
  adaptive tempering, `Ẑ` is consistent rather than strictly unbiased, and `log Ẑ`
  carries downward Jensen bias that shrinks with `n_particles`) for Bayesian model comparison.
"""
function ncp_smc(prob::SellkeProblem,
                 priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                 loglik_fn::Function;
                 alg = SellkeAuto(),
                 n_particles::Integer = 128,
                 ess_target::Real = 0.5,
                 n_rejuv::Integer = 2,
                 latent_dim = :auto,
                 seed::Integer = 1,
                 max_temps::Integer = 60,
                 allow_frozen_fallback::Bool = false,
                 kwargs...)::NCPInferenceResult
    P = Int(n_particles)
    np = length(priors)
    (P >= 16 && np >= 1 && 0.1 <= Float64(ess_target) <= 0.95 && Int(max_temps) >= 1) ||
        throw(ArgumentError("ncp_smc requires n_particles >= 16, >= 1 prior, ess_target ∈ [0.1, 0.95], and max_temps >= 1."))

    p_names = Symbol[first(pr) for pr in priors]
    allunique(p_names) || throw(ArgumentError("Duplicate parameter name(s) in `priors`: $p_names."))
    p_dists = UnivariateDistribution[last(pr) for pr in priors]
    bijs = [_make_bijection(d) for d in p_dists]
    resolved_alg = _select_coupled_alg(prob, alg)
    rng = Random.Xoshiro((seed % UInt64) ⊻ 0xbf58476d1ce4e5b9)

    prob_ref = _make_prior_ref_prob(prob, p_names, p_dists)
    dims = if latent_dim === :auto
        gaussian_noise_dim(prob_ref)
    elseif latent_dim isa NamedTuple
        latent_dim
    else
        d_int = Int(latent_dim)
        (n_thresh = d_int ÷ 2, n_dwell = d_int - d_int ÷ 2, total_dim = d_int)
    end
    _validate_gaussian_lane_census!(prob_ref, resolved_alg, dims, seed;
                                    allow_frozen_fallback = allow_frozen_fallback, kwargs...)
    D = dims.total_dim
    fb_noise = SellkeNoise(seed, 1)

    p_pairs = Vector{Pair{Symbol, Float64}}(undef, np)
    @inline function eval_ll(θ::Vector{Float64}, z::Vector{Float64})::Float64
        for j in 1:np
            p_pairs[j] = p_names[j] => θ[j]
        end
        pr = SciMLBase.remake(prob; p = p_pairs)
        gn = GaussianSellkeNoise(z, dims; fallback = fb_noise, strict = !allow_frozen_fallback)
        sol = SciMLBase.solve(pr, resolved_alg; noise = gn, kwargs...)
        if sol.retcode !== SciMLBase.ReturnCode.Success
            throw(ErrorException("ncp_smc: simulation terminated early with retcode $(sol.retcode); increase `maxevents` or check parameter priors."))
        end
        ll = Float64(loglik_fn(sol))
        return isfinite(ll) ? ll : -Inf
    end

    @inline function eval_lp_jac(η::Vector{Float64})::Tuple{Vector{Float64}, Float64, Float64}
        θ = Vector{Float64}(undef, np)
        lp = 0.0
        lj = 0.0
        for j in 1:np
            xj, jval = _from_unconstrained(bijs[j], η[j])
            θ[j] = xj
            lp += Float64(Distributions.logpdf(p_dists[j], xj))
            lj += jval
        end
        return (θ, lp, lj)
    end

    # Initialize particles from exact prior p(θ) * N(z; 0, I_D), ensuring finite transformed log-prior
    θs = Vector{Vector{Float64}}(undef, P)
    ηs = Vector{Vector{Float64}}(undef, P)
    zs = [randn(rng, D) for _ in 1:P]
    lps = Vector{Float64}(undef, P)
    ljs = Vector{Float64}(undef, P)
    lls = Vector{Float64}(undef, P)
    for p in 1:P
        θ_p = Vector{Float64}(undef, np)
        η_p = Vector{Float64}(undef, np)
        for j in 1:np
            xj = Float64(rand(rng, p_dists[j]))
            bj = bijs[j]
            # Nudge float-rounded support boundary draws directly in-place (preserving exact boundary mass q instead of q^2!)
            if isfinite(bj.hi) && xj >= bj.hi
                xj = prevfloat(bj.hi)
            elseif isfinite(bj.lo) && xj <= bj.lo
                xj = nextfloat(bj.lo)
            end
            θ_p[j] = xj
            η_p[j] = _to_unconstrained(bj, xj)
        end
        θ_rt, lp_rt, lj_rt = eval_lp_jac(η_p)
        lp_exact = 0.0
        for j in 1:np
            lp_exact += Float64(Distributions.logpdf(p_dists[j], θ_p[j]))
        end
        ok_p = (isfinite(lp_exact) && isfinite(lj_rt) &&
                all(j -> isapprox(θ_rt[j], θ_p[j]; rtol = 1e-12, atol = 0.0), 1:np)) ||
               (isfinite(lp_rt) && isfinite(lj_rt))
        if !ok_p
            for attempt in 1:64
                for j in 1:np
                    xj = Float64(rand(rng, p_dists[j]))
                    bj = bijs[j]
                    if isfinite(bj.hi) && xj >= bj.hi
                        xj = prevfloat(bj.hi)
                    elseif isfinite(bj.lo) && xj <= bj.lo
                        xj = nextfloat(bj.lo)
                    end
                    θ_p[j] = xj
                    η_p[j] = _to_unconstrained(bj, xj)
                end
                θ_rt, lp_rt, lj_rt = eval_lp_jac(η_p)
                lp_exact = 0.0
                for j in 1:np
                    lp_exact += Float64(Distributions.logpdf(p_dists[j], θ_p[j]))
                end
                if (isfinite(lp_exact) && isfinite(lj_rt) &&
                    all(j -> isapprox(θ_rt[j], θ_p[j]; rtol = 1e-12, atol = 0.0), 1:np)) ||
                   (isfinite(lp_rt) && isfinite(lj_rt))
                    ok_p = true
                    break
                end
            end
            if !ok_p
                for j in 1:np
                    bj = bijs[j]
                    xj = θ_p[j]
                    if isfinite(bj.hi) && xj >= bj.hi
                        xj = prevfloat(bj.hi)
                    elseif isfinite(bj.lo) && xj <= bj.lo
                        xj = nextfloat(bj.lo)
                    end
                    if !isfinite(Float64(Distributions.logpdf(p_dists[j], xj)))
                        xj = _prior_init_point(p_dists[j])
                    end
                    θ_p[j] = xj
                    η_p[j] = _to_unconstrained(bj, xj)
                end
                θ_rt, lp_rt, lj_rt = eval_lp_jac(η_p)
                lp_exact = sum(Float64(Distributions.logpdf(p_dists[j], θ_p[j])) for j in 1:np)
            end
        end
        if isfinite(lp_exact) && isfinite(lj_rt) && all(j -> isapprox(θ_rt[j], θ_p[j]; rtol = 1e-12, atol = 0.0), 1:np)
            θs[p] = θ_p
            ηs[p] = η_p
            lps[p] = lp_exact
            ljs[p] = lj_rt
        else
            θs[p] = θ_rt
            ηs[p] = η_p
            lps[p] = lp_rt
            ljs[p] = lj_rt
        end
        lls[p] = eval_ll(θs[p], zs[p])
    end
    any(isfinite, lls) ||
        throw(ErrorException("ncp_smc: all $P initial prior particles have nonfinite (-Inf) observation log-likelihood."))

    log_w = fill(-log(Float64(P)), P)
    γ_cur = 0.0
    log_Z = 0.0
    temps = Float64[0.0]
    ess_goal = Float64(ess_target) * P
    last_ess = Float64(P)
    n_acc = 0
    n_prop = 0
    tot_ess_evals = 0
    tot_ess_steps = 0

    function _weights_and_ess(lw_base::Vector{Float64}, dγ::Float64)
        lw_new = Vector{Float64}(undef, P)
        lmax = -Inf
        @inbounds for p in 1:P
            v = lw_base[p] + (dγ == 0.0 ? 0.0 : dγ * lls[p])
            lw_new[p] = v
            if v > lmax
                lmax = v
            end
        end
        isfinite(lmax) || return (lw_new, -Inf, 0.0)
        s1 = 0.0
        s2 = 0.0
        @inbounds for p in 1:P
            w = isfinite(lw_new[p]) ? exp(lw_new[p] - lmax) : 0.0
            s1 += w
            s2 += w * w
        end
        log_inc = lmax + log(s1)
        ess = s2 > 0.0 ? (s1 * s1) / s2 : 0.0
        return (lw_new, log_inc, ess)
    end

    step_count = 0
    while γ_cur < 1.0 && step_count < Int(max_temps)
        step_count += 1
        dγ_max = 1.0 - γ_cur
        lw_full, log_inc_full, ess_full = _weights_and_ess(log_w, dγ_max)

        dγ = dγ_max
        lw_next = lw_full
        log_inc = log_inc_full
        ess_step = ess_full
        if ess_full < ess_goal && step_count < Int(max_temps)
            lo = 0.0
            hi = dγ_max
            for _ in 1:30
                mid = 0.5 * (lo + hi)
                _, _, ess_mid = _weights_and_ess(log_w, mid)
                if ess_mid >= ess_goal
                    lo = mid
                else
                    hi = mid
                end
            end
            dγ = max(lo, 1e-4 * dγ_max)
            lw_next, log_inc, ess_step = _weights_and_ess(log_w, dγ)
        end

        (isfinite(log_inc) && ess_step > 0.0) ||
            throw(ErrorException("ncp_smc: particle degeneracy at temperature γ = $(γ_cur) (no finite-weight particles remain)."))
        last_ess = ess_step
        γ_cur = min(1.0, γ_cur + dγ)
        push!(temps, γ_cur)
        log_Z += log_inc

        # Normalize weights
        ws = Vector{Float64}(undef, P)
        @inbounds for p in 1:P
            ws[p] = isfinite(lw_next[p]) ? exp(lw_next[p] - log_inc) : 0.0
        end
        w_sum = sum(ws)
        ws ./= max(w_sum, 1e-300)

        # Systematic resampling
        cdf = cumsum(ws)
        cdf[end] = 1.0
        u0 = rand(rng) / P
        anc = Vector{Int}(undef, P)
        j = 1
        for p in 1:P
            u = u0 + (p - 1) / P
            while j < P && cdf[j] < u
                j += 1
            end
            anc[p] = j
        end

        θs = [copy(θs[anc[p]]) for p in 1:P]
        ηs = [copy(ηs[anc[p]]) for p in 1:P]
        zs = [copy(zs[anc[p]]) for p in 1:P]
        lps = [lps[anc[p]] for p in 1:P]
        ljs = [ljs[anc[p]] for p in 1:P]
        lls = [lls[anc[p]] for p in 1:P]
        fill!(log_w, -log(Float64(P)))

        # Empirical unconstrained SDs for parameter rejuvenation
        prop_sd = Vector{Float64}(undef, np)
        for dim in 1:np
            _, sd = _safe_mean_sd(Float64[ηs[p][dim] for p in 1:P])
            prop_sd[dim] = max(0.05, 0.75 * sd)
        end

        # Rejuvenation moves at current inverse temperature γ_cur
        for _ in 1:Int(n_rejuv)
            for p in 1:P
                # Tempered ESS on z
                scaled_ll, ev_cnt = _ess_step!(zs[p], γ_cur * lls[p],
                                               zp -> γ_cur * eval_ll(θs[p], zp), rng)
                lls[p] = γ_cur > 0.0 ? scaled_ll / γ_cur : lls[p]
                tot_ess_evals += ev_cnt
                tot_ess_steps += 1

                # Tempered non-centered MH on θ (fixed z)
                η_prop = copy(ηs[p])
                for dim in 1:np
                    η_prop[dim] += prop_sd[dim] * randn(rng)
                end
                θ_prop, lp_prop, lj_prop = eval_lp_jac(η_prop)
                n_prop += 1
                if isfinite(lp_prop)
                    ll_prop = eval_ll(θ_prop, zs[p])
                    log_α = _safe_mh_log_alpha(ll_prop, lls[p], lp_prop, lps[p], lj_prop, ljs[p]; γ = γ_cur)
                    if isfinite(ll_prop) && !isnan(log_α) && log(rand(rng)) < log_α
                        ηs[p] = η_prop
                        θs[p] = θ_prop
                        lps[p] = lp_prop
                        ljs[p] = lj_prop
                        lls[p] = ll_prop
                        n_acc += 1
                    end
                end
            end
        end
    end

    samples = Matrix{Float64}(undef, P, np)
    for p in 1:P, j in 1:np
        samples[p, j] = θs[p][j]
    end
    return _summarize_ncp(p_names, samples, lls, lps,
                          n_acc / max(1, n_prop), tot_ess_evals / max(1, tot_ess_steps),
                          :ncp_smc, log_Z, temps, last_ess)
end

function ncp_smc(prob::SellkeProblem,
                 priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                 obs_model::AbstractObservationModel,
                 y_obs::AbstractVector{<:Real},
                 obs_times::AbstractVector{<:Real};
                 species = nothing,
                 mode::Symbol = :incidence,
                 kwargs...)::NCPInferenceResult
    ll_fn = _make_obs_ll_fn(obs_model, y_obs, obs_times; species = species, mode = mode)
    return ncp_smc(prob, priors, ll_fn; kwargs...)
end

function ncp_smc(prob::SellkeProblem,
                 priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                 obs_model::AbstractObservationModel,
                 obs_data::NamedTuple;
                 species = nothing,
                 mode::Symbol = :incidence,
                 kwargs...)::NCPInferenceResult
    y_vec = hasproperty(obs_data, :counts) ? obs_data.counts :
            hasproperty(obs_data, :y) ? obs_data.y :
            throw(ArgumentError("obs_data NamedTuple must have a `:counts` (or `:y`) field."))
    ts = _resolve_obs_times(prob, obs_model, obs_data, y_vec, mode)
    return ncp_smc(prob, priors, obs_model, y_vec, ts;
                   species = species, mode = mode, kwargs...)
end

# ---------------------------------------------------------------------------
# 3. Centered DA-MCMC & Ancillarity–Sufficiency Interweaving (ASIS)
#    (Neal & Roberts 2005; Yu & Meng 2011; Rippler 2025/2026)
# ---------------------------------------------------------------------------

@inline function _std_norm_invcdf(u::Float64)::Float64
    return Float64(Distributions.quantile(Distributions.Normal(), clamp(u, 1e-15, 1.0 - 1e-15)))
end

# Reconstruct GaussianSellkeNoise threshold coordinates z[1:n_thresh] under parameter vector `p_new`
# so that SellkeOrderStat reproduces the exact realized infection times of `sol` while drawing
# exact conditional tail thresholds for uninfected susceptibles (memoryless Exp(1) tail).
function _reconstruct_orderstat_thresholds!(z::Vector{Float64}, n_thresh::Int, n_dwell::Int,
                                            prob_new::SellkeProblem, sol::SellkeSolution,
                                            rng::AbstractRNG)
    dims = (n_thresh = n_thresh, n_dwell = n_dwell)
    return _reconstruct_orderstat_thresholds!(z, dims, prob_new, sol, rng)
end

function _reconstruct_orderstat_thresholds!(z::Vector{Float64}, dims::NamedTuple,
                                            prob_new::SellkeProblem, sol::SellkeSolution,
                                            rng::AbstractRNG)
    report = prob_new.report
    sc = report.structural
    ad = sc.adapted
    length(sc.driven) == 1 ||
        throw(ArgumentError("Centered/ASIS exact threshold inversion requires a single driven susceptible class."))
    s_idx = sc.driven[1]
    c_idx = 1
    S0 = Int(prob_new.u0[s_idx])
    plan = _get_cached_driven_plan(report, prob_new.exit_grouping)
    g_ids = plan.groups_by_class[c_idx]
    length(g_ids) == 1 ||
        throw(ArgumentError("Centered/ASIS exact threshold inversion requires a single driven exit group on the susceptible class."))
    grp = plan.groups[g_ids[1]]
    rx_set = Set(grp.rx_idxs)

    rgf!, has_params = _get_param_propensity_rgf(ad)
    pvec_new = _prob_pvec(prob_new)
    n_sp = length(ad.species_names)
    n_rx = length(ad.reactions)
    rates = zeros(Float64, n_rx)
    u_float = zeros(Float64, n_sp)
    gn_tmp = GaussianSellkeNoise(z, dims)

    ts = sol.t
    us = sol.u
    n_pts = length(ts)

    acc_B = 0.0
    inf_k = 0
    for idx in 1:(n_pts - 1)
        dt = ts[idx + 1] - ts[idx]
        u_cur = us[idx]
        u_nxt = us[idx + 1]
        if dt > 0.0 && u_cur[s_idx] > 0
            @inbounds for j in 1:n_sp
                u_float[j] = Float64(u_cur[j])
            end
            _eval_prop_pvec!(rgf!, has_params, rates, u_float, pvec_new, ts[idx])
            tot_a = 0.0
            for r in rx_set
                tot_a += max(0.0, rates[r])
            end
            acc_B += tot_a * dt
        end
        dS = Int(u_cur[s_idx]) - Int(u_nxt[s_idx])
        if dS > 0
            for _ in 1:dS
                inf_k += 1
                pos = _gaussian_coord(gn_tmp, LANE_Q_ORD, grp.class_idx, grp.group_local - 1, inf_k)
                if pos > 0
                    Dk = max(1e-15, acc_B)
                    z[pos] = Float64(Distributions.invlogccdf(Distributions.Normal(), -Dk))
                end
                acc_B = 0.0
            end
        end
    end

    # First uninfected susceptible conditioned on surviving remaining cumulative pressure
    if us[end][s_idx] > 0
        pos_tail = _gaussian_coord(gn_tmp, LANE_Q_ORD, grp.class_idx, grp.group_local - 1, inf_k + 1)
        if pos_tail > 0
            D_tail = max(0.0, acc_B) + (-log(max(1e-15, rand(rng))))
            z[pos_tail] = Float64(Distributions.invlogccdf(Distributions.Normal(), -D_tail))
        end
    end
    # Remaining untouched thresholds drawn fresh from N(0, 1)
    for k in (inf_k + 2):S0
        pos = _gaussian_coord(gn_tmp, LANE_Q_ORD, grp.class_idx, grp.group_local - 1, k)
        if pos > 0
            z[pos] = randn(rng)
        end
    end
    return z
end

function _centered_or_asis_mcmc(prob::SellkeProblem,
                                priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                                loglik_fn::Function,
                                mode_alg::Symbol;
                                n_samples::Integer = 400,
                                burnin::Integer = 150,
                                thin::Integer = 1,
                                proposal_scale::Real = 0.25,
                                latent_dim = :auto,
                                seed::Integer = 1,
                                init_params = nothing,
                                allow_frozen_fallback::Bool = false,
                                kwargs...)::NCPInferenceResult
    if (haskey(kwargs, :saveat) && kwargs[:saveat] !== nothing) ||
       (haskey(prob.kwargs, :saveat) && prob.kwargs[:saveat] !== nothing)
        throw(ArgumentError("`$(mode_alg)` requires full event-time trajectories for exact inverse-Sellke threshold reconstruction; do not pass `saveat` on the problem or call (evaluate observations inside `loglik_fn` / `obs_model` instead)."))
    end
    if (haskey(kwargs, :save_everystep) && kwargs[:save_everystep] == false) ||
       (haskey(prob.kwargs, :save_everystep) && prob.kwargs[:save_everystep] == false)
        throw(ArgumentError("`$(mode_alg)` requires `save_everystep = true` for exact inverse-Sellke threshold reconstruction."))
    end
    if (haskey(kwargs, :save_events) && kwargs[:save_events] == false) ||
       (haskey(prob.kwargs, :save_events) && prob.kwargs[:save_events] == false)
        throw(ArgumentError("`$(mode_alg)` requires `save_events = true` for exact inverse-Sellke threshold reconstruction."))
    end
    ns = Int(n_samples)
    nb = Int(burnin)
    th = max(1, Int(thin))
    np = length(priors)
    (ns >= 4 && nb >= 0 && np >= 1) ||
        throw(ArgumentError("Requires n_samples >= 4, burnin >= 0, and >= 1 prior."))

    ad = prob.report.structural.adapted
    sc = prob.report.structural
    length(sc.driven) == 1 ||
        throw(ArgumentError("`$mode_alg` requires a single driven susceptible class (e.g., SIR/SEIR)."))
    p_names = Symbol[first(pr) for pr in priors]
    allunique(p_names) || throw(ArgumentError("Duplicate parameter name(s) in `priors`: $p_names."))
    p_dists = UnivariateDistribution[last(pr) for pr in priors]
    bijs = [_make_bijection(d) for d in p_dists]
    rng = Random.Xoshiro((seed % UInt64) ⊻ 0xbf58476d1ce4e5b9)
    prob_ref = _make_prior_ref_prob(prob, p_names, p_dists)

    !any(r -> sc.reaction_kinds[r] === :entry, prob_ref.report.active_reactions) ||
        throw(ArgumentError("`$mode_alg` requires a closed population without entry/birth reactions."))
    s_chk_idx = sc.driven[1]
    if any(r -> any(pr -> pr[1] == s_chk_idx && pr[2] > 0, ad.reactions[r].net), prob_ref.report.active_reactions)
        throw(ArgumentError("`$mode_alg` does not support re-entry / waning back into the susceptible class `:$(ad.species_names[s_chk_idx])` (SIRS); use `ncp_elliptical_slice` or `ncp_smc`."))
    end

    is_markov = _is_pure_markov(prob_ref)
    is_markov ||
        throw(ArgumentError("`$mode_alg` currently requires a pure-jump Markov model with fixed autonomous exit rates; use `ncp_elliptical_slice` or `ncp_smc` for non-Markovian models."))
    plan_chk = _get_cached_driven_plan(prob_ref.report, prob_ref.exit_grouping)
    (!isempty(plan_chk.groups_by_class) && length(plan_chk.groups_by_class[1]) == 1) ||
        throw(ArgumentError("`$mode_alg` requires a single driven exit group on the susceptible class."))
    grp_chk = plan_chk.groups[plan_chk.groups_by_class[1][1]]
    length(grp_chk.outcome_nets) == 1 ||
        throw(ArgumentError("`$mode_alg` requires a single deterministic driven exit outcome (no multi-outcome driven branching on the susceptible class); use `ncp_elliptical_slice` or `ncp_smc`."))
    pvec_base = _prob_pvec(prob)

    # Verify inferred parameters enter driven hazards only (do not alter autonomous dwell exits,
    # since _reconstruct_orderstat_thresholds! inverts LANE_Q_ORD while holding LANE_DWELL fixed)
    base_auto = compile_autonomous_exits(prob_ref.report)
    for j in 1:np
        v1 = Float64(rand(rng, p_dists[j]))
        v2 = Float64(rand(rng, p_dists[j]))
        if v1 == v2
            v2 = _prior_init_point(p_dists[j])
        end
        if v1 != v2
            pr1 = SciMLBase.remake(prob_ref; p = [p_names[j] => v1])
            pr2 = SciMLBase.remake(prob_ref; p = [p_names[j] => v2])
            a1 = compile_autonomous_exits(pr1.report)
            a2 = compile_autonomous_exits(pr2.report)
            for a_sp in keys(base_auto)
                if haskey(a1, a_sp) && haskey(a2, a_sp)
                    if a1[a_sp].total_rate != a2[a_sp].total_rate || a1[a_sp].rates != a2[a_sp].rates
                        throw(ArgumentError("`$mode_alg` currently requires inferred parameters to affect driven (infection) hazards only; parameter `:$(p_names[j])` alters autonomous dwell/recovery rates. Use `ncp_elliptical_slice` or `ncp_smc` when inferring dwell/recovery parameters."))
                    end
                end
            end
        end
    end

    dims = if latent_dim === :auto
        gaussian_noise_dim(prob_ref)
    elseif latent_dim isa NamedTuple
        latent_dim
    else
        d_int = Int(latent_dim)
        (n_thresh = d_int ÷ 2, n_dwell = d_int - d_int ÷ 2, total_dim = d_int)
    end
    _validate_gaussian_lane_census!(prob_ref, SellkeOrderStat(), dims, seed;
                                    allow_frozen_fallback = allow_frozen_fallback, kwargs...)
    D = dims.total_dim
    fb_noise = SellkeNoise(seed, 1)

    function _make_pmap(θ::Vector{Float64})
        pmap = [ad.parameter_names[i] => pvec_base[i] for i in eachindex(ad.parameter_names)]
        for j in 1:np
            pidx = findfirst(==(p_names[j]), ad.parameter_names)
            pidx === nothing && throw(ArgumentError("Parameter :$(p_names[j]) not found."))
            pmap[pidx] = p_names[j] => θ[j]
        end
        return pmap
    end

    @inline function sim_and_ll(θ::Vector{Float64}, z::Vector{Float64})
        pmap = _make_pmap(θ)
        pr = SciMLBase.remake(prob; p = pmap)
        gn = GaussianSellkeNoise(z, dims; fallback = fb_noise, strict = !allow_frozen_fallback)
        sol = SciMLBase.solve(pr, SellkeOrderStat(); noise = gn, save_events = true, kwargs...)
        if sol.retcode !== SciMLBase.ReturnCode.Success
            throw(ErrorException("$mode_alg: simulation terminated early with retcode $(sol.retcode); increase `maxevents` or check parameter priors."))
        end
        ll = Float64(loglik_fn(sol))
        return (sol, isfinite(ll) ? ll : -Inf)
    end

    @inline function eval_path_ll(sol::SellkeSolution, θ::Vector{Float64})::Float64
        pmap = _make_pmap(θ)
        ll = is_markov ? loglikelihood_jump_path(sol, pmap) : loglikelihood_sellke_path(sol, pmap)
        return isfinite(ll) ? Float64(ll) : -Inf
    end

    @inline function eval_lp_jac(η::Vector{Float64})
        θ = Vector{Float64}(undef, np)
        lp = 0.0
        lj = 0.0
        for j in 1:np
            xj, jval = _from_unconstrained(bijs[j], η[j])
            θ[j] = xj
            lp += Float64(Distributions.logpdf(p_dists[j], xj))
            lj += jval
        end
        return (θ, lp, lj)
    end

    # Initialize at a point with finite prior density, finite Jacobian, and finite observation log-likelihood
    θ_cur = init_params !== nothing ? Float64[Float64(init_params[j]) for j in 1:np] :
            Float64[_prior_init_point(d) for d in p_dists]
    η_cur = [_to_unconstrained(bijs[j], θ_cur[j]) for j in 1:np]
    θ_cur, lp_cur, lj_cur = eval_lp_jac(η_cur)
    if !(isfinite(lp_cur) && isfinite(lj_cur))
        for _ in 1:64
            for j in 1:np
                xj = Float64(rand(rng, p_dists[j]))
                bj = bijs[j]
                if isfinite(bj.hi) && xj >= bj.hi
                    xj = prevfloat(bj.hi)
                elseif isfinite(bj.lo) && xj <= bj.lo
                    xj = nextfloat(bj.lo)
                end
                η_cur[j] = _to_unconstrained(bj, xj)
            end
            θ_cur, lp_cur, lj_cur = eval_lp_jac(η_cur)
            (isfinite(lp_cur) && isfinite(lj_cur)) && break
        end
    end
    (isfinite(lp_cur) && isfinite(lj_cur)) ||
        throw(ArgumentError("Could not find an initial parameter point with finite prior density."))
    z_cur = randn(rng, D)
    sol_cur, ll_cur = sim_and_ll(θ_cur, z_cur)
    for _ in 1:40
        isfinite(ll_cur) && break
        z_cur = randn(rng, D)
        sol_cur, ll_cur = sim_and_ll(θ_cur, z_cur)
    end
    isfinite(ll_cur) || throw(ArgumentError("Could not find finite initial observation log-likelihood."))

    step_c = fill(Float64(proposal_scale), np)
    step_nc = fill(Float64(proposal_scale), np)
    n_prop = 0
    n_acc = 0
    tot_ess_evals = 0
    tot_ess_steps = 0

    total_iters = nb + ns * th
    samples = Matrix{Float64}(undef, ns, np)
    logliks = Vector{Float64}(undef, ns)
    logpriors = Vector{Float64}(undef, ns)
    keep_idx = 0

    for it in 1:total_iters
        # 1. Trajectory update: ESS on z | (θ, y_obs)
        ll_cur, ev_cnt = _ess_step!(z_cur, ll_cur, zp -> sim_and_ll(θ_cur, zp)[2], rng)
        sol_cur, ll_cur = sim_and_ll(θ_cur, z_cur)
        tot_ess_evals += ev_cnt
        tot_ess_steps += 1

        # 2. Centered parameter update: θ | (X = sol_cur, y_obs) holding trajectory fixed
        path_ll_cur = eval_path_ll(sol_cur, θ_cur)
        η_prop = copy(η_cur)
        for j in 1:np
            η_prop[j] += step_c[j] * randn(rng)
        end
        θ_prop, lp_prop, lj_prop = eval_lp_jac(η_prop)
        n_prop += 1
        acc_c = false
        if isfinite(lp_prop)
            path_ll_prop = eval_path_ll(sol_cur, θ_prop)
            pr_prop = SciMLBase.remake(prob; p = _make_pmap(θ_prop))
            sol_prop_view = SellkeSolution(sol_cur.t, sol_cur.u, pr_prop, sol_cur.alg, sol_cur.retcode,
                                           sol_cur.species_names, sol_cur.events, sol_cur.n_events,
                                           sol_cur.rebase_count, sol_cur.min_margin, sol_cur.severity,
                                           sol_cur.final_pressure, sol_cur.noise, pr_prop.report,
                                           sol_cur.transmission_tree, sol_cur.hybrid_metadata, sol_cur.observation_mode)
            obs_ll_prop = Float64(loglik_fn(sol_prop_view))
            log_α = isfinite(obs_ll_prop) ?
                    _safe_mh_log_alpha(obs_ll_prop, ll_cur, lp_prop, lp_cur, lj_prop, lj_cur;
                                       extra_prop = path_ll_prop, extra_cur = path_ll_cur) :
                    -Inf
            if isfinite(obs_ll_prop) && isfinite(path_ll_prop) && !isnan(log_α) && log(rand(rng)) < log_α
                η_cur = η_prop
                θ_cur = θ_prop
                lp_cur = lp_prop
                lj_cur = lj_prop
                # Exact inverse-Sellke threshold reconstruction for θ_prop on fixed trajectory sol_cur
                _reconstruct_orderstat_thresholds!(z_cur, dims, pr_prop, sol_cur, rng)
                sol_re, ll_re = sim_and_ll(θ_cur, z_cur)
                replay_ok = (sol_re.n_events == sol_cur.n_events) &&
                            (sol_re.u[end] == sol_cur.u[end]) &&
                            (sol_re.events !== nothing && sol_cur.events !== nothing) &&
                            (sol_re.events.reaction_ids == sol_cur.events.reaction_ids) &&
                            (length(sol_re.events.times) == length(sol_cur.events.times)) &&
                            all(k -> abs(sol_re.events.times[k] - sol_cur.events.times[k]) <=
                                     1e-7 * (1.0 + abs(sol_cur.events.times[k])),
                                eachindex(sol_cur.events.times))
                if !replay_ok
                    throw(ErrorException("$(mode_alg): inverse-Sellke threshold reconstruction failed to replay exact event trajectory (expected $(sol_cur.n_events) events / end state $(sol_cur.u[end]), got $(sol_re.n_events) / $(sol_re.u[end]))."))
                end
                sol_cur, ll_cur = sol_re, ll_re
                n_acc += 1
                acc_c = true
            end
        end
        if it <= nb
            adj = exp((acc_c ? 0.70 : -0.30) / sqrt(Float64(it) + 10.0))
            for j in 1:np
                step_c[j] = clamp(step_c[j] * adj, 1e-3, 3.0)
            end
        end

        # 3. For ASIS: also perform a Non-Centered parameter update θ | (z_cur, y_obs)
        if mode_alg === :asis_sellke_mcmc
            η_prop2 = copy(η_cur)
            for j in 1:np
                η_prop2[j] += step_nc[j] * randn(rng)
            end
            θ_prop2, lp_prop2, lj_prop2 = eval_lp_jac(η_prop2)
            n_prop += 1
            acc_nc = false
            if isfinite(lp_prop2)
                sol_prop2, ll_prop2 = sim_and_ll(θ_prop2, z_cur)
                log_α2 = _safe_mh_log_alpha(ll_prop2, ll_cur, lp_prop2, lp_cur, lj_prop2, lj_cur)
                if isfinite(ll_prop2) && !isnan(log_α2) && log(rand(rng)) < log_α2
                    η_cur = η_prop2
                    θ_cur = θ_prop2
                    lp_cur = lp_prop2
                    lj_cur = lj_prop2
                    sol_cur = sol_prop2
                    ll_cur = ll_prop2
                    n_acc += 1
                    acc_nc = true
                end
            end
            if it <= nb
                adj2 = exp((acc_nc ? 0.70 : -0.30) / sqrt(Float64(it) + 10.0))
                for j in 1:np
                    step_nc[j] = clamp(step_nc[j] * adj2, 1e-3, 3.0)
                end
            end
        end

        if it > nb && ((it - nb) % th == 0)
            keep_idx += 1
            for j in 1:np
                samples[keep_idx, j] = θ_cur[j]
            end
            logliks[keep_idx] = ll_cur
            logpriors[keep_idx] = lp_cur
        end
    end

    return _summarize_ncp(p_names, samples, logliks, logpriors,
                          n_acc / max(1, n_prop), tot_ess_evals / max(1, tot_ess_steps),
                          mode_alg, NaN, Float64[], nothing)
end

"""
    centered_da_mcmc(prob::SellkeProblem, priors, obs_model, obs_data;
                     n_samples = 400, burnin = 150, seed = 1, kwargs...) -> NCPInferenceResult

Centered Data-Augmentation MCMC for partially observed single-driven-class
epidemics: alternates Elliptical Slice Sampling over latent trajectories `X | (θ, y_obs)`
with **centered** parameter updates `θ | (X, y_obs)` holding the realized jump path fixed
(evaluated via exact `loglikelihood_jump_path` / `loglikelihood_sellke_path` followed by
exact inverse-Sellke threshold reconstruction).

Strong when observations tightly constrain the realized trajectory (where global
non-centering can slow down); compare with [`ncp_elliptical_slice`](@ref) and
[`asis_sellke_mcmc`](@ref).
"""
function centered_da_mcmc(prob::SellkeProblem,
                          priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                          loglik_fn::Function; kwargs...)::NCPInferenceResult
    return _centered_or_asis_mcmc(prob, priors, loglik_fn, :centered_da_mcmc; kwargs...)
end

function centered_da_mcmc(prob::SellkeProblem,
                          priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                          obs_model::AbstractObservationModel,
                          y_obs::AbstractVector{<:Real},
                          obs_times::AbstractVector{<:Real};
                          species = nothing, mode::Symbol = :incidence, kwargs...)::NCPInferenceResult
    ll_fn = _make_obs_ll_fn(obs_model, y_obs, obs_times; species = species, mode = mode)
    return centered_da_mcmc(prob, priors, ll_fn; kwargs...)
end

function centered_da_mcmc(prob::SellkeProblem,
                          priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                          obs_model::AbstractObservationModel,
                          obs_data::NamedTuple;
                          species = nothing, mode::Symbol = :incidence, kwargs...)::NCPInferenceResult
    y_vec = hasproperty(obs_data, :counts) ? obs_data.counts :
            hasproperty(obs_data, :y) ? obs_data.y :
            throw(ArgumentError("obs_data NamedTuple must have a `:counts` (or `:y`) field."))
    ts = _resolve_obs_times(prob, obs_model, obs_data, y_vec, mode)
    return centered_da_mcmc(prob, priors, obs_model, y_vec, ts;
                            species = species, mode = mode, kwargs...)
end

"""
    asis_sellke_mcmc(prob::SellkeProblem, priors, obs_model, obs_data;
                     n_samples = 400, burnin = 150, seed = 1, kwargs...) -> NCPInferenceResult

Ancillarity–Sufficiency Interweaving Strategy (ASIS; Yu & Meng 2011) for Sellke
epidemics: interweaves a **centered** `θ | X` update (exact path likelihood +
inverse-Sellke threshold reconstruction) with a **non-centered** `θ | z` update
(fixed `GaussianSellkeNoise` tape) and Elliptical Slice Sampling over `z`, combining
strong mixing under *both* weak/noisy and tight/high-precision surveillance data.
"""
function asis_sellke_mcmc(prob::SellkeProblem,
                          priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                          loglik_fn::Function; kwargs...)::NCPInferenceResult
    return _centered_or_asis_mcmc(prob, priors, loglik_fn, :asis_sellke_mcmc; kwargs...)
end

function asis_sellke_mcmc(prob::SellkeProblem,
                          priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                          obs_model::AbstractObservationModel,
                          y_obs::AbstractVector{<:Real},
                          obs_times::AbstractVector{<:Real};
                          species = nothing, mode::Symbol = :incidence, kwargs...)::NCPInferenceResult
    ll_fn = _make_obs_ll_fn(obs_model, y_obs, obs_times; species = species, mode = mode)
    return asis_sellke_mcmc(prob, priors, ll_fn; kwargs...)
end

function asis_sellke_mcmc(prob::SellkeProblem,
                          priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                          obs_model::AbstractObservationModel,
                          obs_data::NamedTuple;
                          species = nothing, mode::Symbol = :incidence, kwargs...)::NCPInferenceResult
    y_vec = hasproperty(obs_data, :counts) ? obs_data.counts :
            hasproperty(obs_data, :y) ? obs_data.y :
            throw(ArgumentError("obs_data NamedTuple must have a `:counts` (or `:y`) field."))
    ts = _resolve_obs_times(prob, obs_model, obs_data, y_vec, mode)
    return asis_sellke_mcmc(prob, priors, obs_model, y_vec, ts;
                            species = species, mode = mode, kwargs...)
end
