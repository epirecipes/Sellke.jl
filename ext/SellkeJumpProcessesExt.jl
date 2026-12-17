module SellkeJumpProcessesExt

using Sellke
using JumpProcesses
using SciMLBase
using Random
using Symbolics

function _compile_scalar_propensity(ad::Sellke.AdaptedSystem, rx::Sellke.AdaptedReaction,
                                    p_vec::Vector{Float64})
    if isempty(ad.parameters)
        fn = Base.@lock Sellke._SYMBOLICS_LOCK begin
            Symbolics.build_function(rx.propensity_expr, ad.species, ad.iv; expression = Val(false))
        end
        return (u, t) -> fn(u, t)
    else
        fn = Base.@lock Sellke._SYMBOLICS_LOCK begin
            Symbolics.build_function(rx.propensity_expr, ad.species, ad.parameters, ad.iv;
                                     expression = Val(false))
        end
        return (u, t) -> fn(u, p_vec, t)
    end
end

function _build_jump_problem(prob::Sellke.SellkeProblem,
                             aggregator::JumpProcesses.AbstractAggregatorAlgorithm;
                             expand_erlang::Bool = false,
                             approximate::Symbol = :none,
                             max_stages::Int = 50,
                             continuous_flow::Union{Nothing, Sellke.ContinuousFlow} = nothing,
                             force_counts::Bool = false,
                             save_positions::Tuple{Bool, Bool} = (false, false),
                             kwargs...)
    eff_cf = Sellke._resolve_problem_flow(prob, continuous_flow)
    tr = Sellke._analyze_conversion_traits(prob; continuous_flow = eff_cf)
    Sellke._validate_conversion_common(prob, tr, "JumpProblem";
                                       exact_target = true,
                                       expand_erlang = expand_erlang,
                                       approximate = approximate,
                                       force_counts = force_counts,
                                       allow_heterogeneity = false,
                                       allow_continuous_flow = true)

    low = Sellke._lower_to_markov_system(prob; expand_erlang = expand_erlang,
                                         approximate = approximate,
                                         max_stages = max_stages, for_fluid = false)

    if eff_cf === nothing
        return JumpProcesses.JumpProblem(low.rn, low.u0_pairs, prob.tspan, low.p_pairs;
                                         aggregator = aggregator,
                                         save_positions = save_positions,
                                         kwargs...)
    end

    if (!isempty(low.stage_map) || any(<=(0), low.orig_rx_idxs)) && eff_cf.jump_affect! !== nothing
        throw(ArgumentError("Cannot combine `ContinuousFlow` with `jump_affect!` and `expand_erlang = true` because Erlang stage expansion renumbers reactions; use `SellkeHybrid(...)` directly."))
    end

    # Coupled continuous ODE + VariableRateJump PDMP in SciML
    prob_low = low.expanded ?
        Sellke.SellkeProblem(low.rn, low.u0_pairs, prob.tspan, low.p_pairs; equivalence = :counts) :
        prob
    rep_low = prob_low.report
    ad_low = rep_low.structural.adapted
    p_vec = Float64[rep_low.param_values[p] for p in ad_low.parameters]
    n_sp = length(ad_low.species)
    n_rx = length(ad_low.reactions)
    n_xc = length(eff_cf.u0)
    is_exp = low.expanded
    stage_to_orig = low.stage_to_orig
    n_orig = low.n_orig

    rx_gid = zeros(Int, n_rx)
    if eff_cf.hazard_multiplier !== nothing
        dp_orig = Sellke._get_cached_driven_plan(prob.report, prob.exit_grouping)
        orig_to_gid = Dict{Int, Int}()
        for (g_id, grp) in enumerate(dp_orig.groups)
            for r_orig in grp.rx_idxs
                orig_to_gid[r_orig] = g_id
            end
        end
        for r_low in 1:n_rx
            ro = low.orig_rx_idxs[r_low]
            if ro > 0 && haskey(orig_to_gid, ro)
                rx_gid[r_low] = orig_to_gid[ro]
            end
        end
    end

    u0_full = vcat(Float64.(low.u0_vec), copy(eff_cf.u0))
    cf_f! = eff_cf.f!
    function _pdmp_ode!(du, u, p, t)
        @inbounds for i in 1:n_sp
            du[i] = 0.0
        end
        xd = @view u[1:n_sp]
        xc = @view u[(n_sp + 1):(n_sp + n_xc)]
        dxc = @view du[(n_sp + 1):(n_sp + n_xc)]
        if is_exp
            xd_o = Vector{eltype(u)}(undef, n_orig)
            Sellke._project_expanded_state!(xd_o, xd, stage_to_orig)
            cf_f!(dxc, xc, xd_o, t)
        else
            cf_f!(dxc, xc, xd, t)
        end
        return nothing
    end
    ode_prob = SciMLBase.ODEProblem(_pdmp_ode!, u0_full, prob.tspan)

    hm = eff_cf.hazard_multiplier
    used_gids = sort!(unique(g for g in rx_gid if g > 0))
    function _validate_jump_hm(u_acc, t_acc, neg_tol::Float64 = 1e-12)
        hm === nothing && return nothing
        xd_hm = is_exp ? Sellke._project_expanded_state!(zeros(eltype(u_acc), n_orig), @view(u_acc[1:n_sp]), stage_to_orig) : @view(u_acc[1:n_sp])
        xc_hm = @view u_acc[(n_sp + 1):(n_sp + n_xc)]
        for g_r in used_gids
            mv_a = hm(xc_hm, xd_hm, g_r, t_acc)
            mv_p = Sellke._primal_f64(mv_a)
            if !isfinite(mv_p) || mv_p < -neg_tol
                throw(DomainError(mv_a, "ContinuousFlow hazard_multiplier returned invalid value $mv_a at t=$t_acc for group $g_r."))
            end
        end
        return nothing
    end
    if hm !== nothing
        _validate_jump_hm(u0_full, Float64(prob.tspan[1]))
    end
    ja! = eff_cf.jump_affect!
    vrjs = JumpProcesses.VariableRateJump[]
    for r_idx in 1:n_rx
        rx_r = ad_low.reactions[r_idx]
        net_r = rx_r.net
        subs_r = rx_r.substrates
        gid_r = rx_gid[r_idx]
        # Per-reaction scalar propensity: O(1) per jump!
        prop_r = _compile_scalar_propensity(ad_low, rx_r, p_vec)
        rate_fn = (u, p, t) -> begin
            xd = @view u[1:n_sp]
            @inbounds for (si, st) in subs_r
                xd[si] < st && return zero(eltype(u))
            end
            rv_raw = prop_r(xd, t)
            rv_p = Sellke._primal_f64(rv_raw)
            if !isfinite(rv_p) || rv_p < -1e-12
                throw(DomainError(rv_raw, "Reaction propensity for reaction $r_idx returned invalid value $rv_raw at t=$t."))
            end
            rv = rv_p >= 0.0 ? rv_raw : zero(rv_raw)
            if hm !== nothing && gid_r > 0
                xc = @view u[(n_sp + 1):(n_sp + n_xc)]
                mv = if is_exp
                    xd_o = Vector{eltype(u)}(undef, n_orig)
                    Sellke._project_expanded_state!(xd_o, xd, stage_to_orig)
                    hm(xc, xd_o, gid_r, t)
                else
                    hm(xc, xd, gid_r, t)
                end
                mv_p = Sellke._primal_f64(mv)
                if !isfinite(mv_p) || (!(hm isa Sellke._FlowHazardMult) && mv_p < -1e-12)
                    throw(DomainError(mv, "ContinuousFlow hazard_multiplier returned invalid value $mv at t=$t for group $gid_r."))
                end
                rv = mv_p >= 0.0 ? rv * mv : zero(rv * mv)
            end
            return rv
        end
        orig_r_idx = low.orig_rx_idxs[r_idx]
        affect_fn! = integrator -> begin
            @inbounds for (si, dn) in net_r
                integrator.u[si] += dn
            end
            if ja! !== nothing
                xd = @view integrator.u[1:n_sp]
                xc = @view integrator.u[(n_sp + 1):(n_sp + n_xc)]
                ja!(xc, xd, orig_r_idx, integrator.t)
            end
            return nothing
        end
        push!(vrjs, JumpProcesses.VariableRateJump(rate_fn, affect_fn!; save_positions = save_positions))
    end

    if hm isa Sellke._FlowHazardMult && !isempty(used_gids)
        hm_cb = SciMLBase.DiscreteCallback(
            (u, t, integrator) -> true,
            integrator -> begin
                nt = (hasproperty(integrator, :opts) && hasproperty(integrator.opts, :abstol)) ?
                     max(1e-12, 100.0 * Float64(maximum(integrator.opts.abstol))) : 1e-12
                _validate_jump_hm(integrator.u, integrator.t, nt)
                if !(integrator isa NamedTuple)
                    try SciMLBase.u_modified!(integrator, false) catch end
                end
            end;
            save_positions = (false, false),
        )
        if haskey(kwargs, :callback) && kwargs[:callback] !== nothing
            cb_comb = SciMLBase.CallbackSet(hm_cb, kwargs[:callback])
            kw_nocb = Base.structdiff(NamedTuple(kwargs), (callback = nothing,))
            return JumpProcesses.JumpProblem(ode_prob, aggregator, vrjs...;
                                             save_positions = save_positions, callback = cb_comb, kw_nocb...)
        end
        kw_nocb = haskey(kwargs, :callback) ? Base.structdiff(NamedTuple(kwargs), (callback = nothing,)) : NamedTuple(kwargs)
        return JumpProcesses.JumpProblem(ode_prob, aggregator, vrjs...;
                                         save_positions = save_positions, callback = hm_cb, kw_nocb...)
    end
    return JumpProcesses.JumpProblem(ode_prob, aggregator, vrjs...;
                                     save_positions = save_positions, kwargs...)
end

function JumpProcesses.JumpProblem(prob::Sellke.SellkeProblem,
                                   aggregator::JumpProcesses.AbstractAggregatorAlgorithm;
                                   expand_erlang::Bool = false,
                                   approximate::Symbol = :none,
                                   max_stages::Int = 50,
                                   continuous_flow::Union{Nothing, Sellke.ContinuousFlow} = nothing,
                                   force_counts::Bool = false,
                                   save_positions::Tuple{Bool, Bool} = (false, false),
                                   kwargs...)
    return _build_jump_problem(prob, aggregator;
                               expand_erlang = expand_erlang,
                               approximate = approximate,
                               max_stages = max_stages,
                               continuous_flow = continuous_flow,
                               force_counts = force_counts,
                               save_positions = save_positions,
                               kwargs...)
end

function JumpProcesses.JumpProblem(prob::Sellke.SellkeProblem;
                                   aggregator::JumpProcesses.AbstractAggregatorAlgorithm = JumpProcesses.SortingDirect(),
                                   kwargs...)
    return JumpProcesses.JumpProblem(prob, aggregator; kwargs...)
end

function _to_jump_problem_impl(prob::Sellke.SellkeProblem, aggregator = nothing; kwargs...)
    agg = aggregator === nothing ? JumpProcesses.SortingDirect() : aggregator
    return JumpProcesses.JumpProblem(prob, agg; kwargs...)
end

"""
    SciMLBase.solve(prob::SellkeProblem, alg::JumpProcesses.AbstractAggregatorAlgorithm;
                    expand_erlang = false, approximate = :none, max_stages = 50,
                    continuous_flow = nothing, force_counts = false,
                    save_positions = nothing, stepper = JumpProcesses.SSAStepper(),
                    rng = nothing, seed = nothing, kwargs...)

Convert `prob` into a `JumpProcesses.JumpProblem` with aggregator `alg` and
solve it using `stepper` (default `SSAStepper()` for autonomous pure-jump CTMCs).
Defaults `save_positions` to `(false, false)` when `saveat` is specified and
`(true, true)` otherwise. Forwards `prob.noise` deterministically into
`JumpProblem`'s RNG unless `rng` or `seed` is explicitly passed.
"""
function SciMLBase.solve(prob::Sellke.SellkeProblem,
                         alg::JumpProcesses.AbstractAggregatorAlgorithm;
                         expand_erlang::Bool = false,
                         approximate::Symbol = :none,
                         max_stages::Int = 50,
                         continuous_flow::Union{Nothing, Sellke.ContinuousFlow} = nothing,
                         force_counts::Bool = false,
                         save_positions::Union{Nothing, Tuple{Bool, Bool}} = nothing,
                         stepper = JumpProcesses.SSAStepper(),
                         rng = nothing,
                         seed::Union{Nothing, Integer} = nothing,
                         kwargs...)
    tr = Sellke._analyze_conversion_traits(prob; continuous_flow = continuous_flow)
    if stepper isa JumpProcesses.SSAStepper && (tr.time_dependent || tr.has_continuous_flow)
        throw(ArgumentError("`SSAStepper()` cannot integrate time-varying `VariableRateJump`s or `ContinuousFlow`. Pass an ODE solver via `stepper = Tsit5()`, convert with `JumpProblem(prob, alg)`, or solve with `SellkeHybrid(...)`."))
    end
    sellke_only_kws = (:save_events, :save_transmission_tree, :maxevents, :noise,
                       :seed, :replicate, :equivalence, :exit_grouping,
                       :initial_condition, :counter_species, :allow_shed_species,
                       :continuous_flow, :interventions)
    for k_prob in (:initial_condition, :equivalence, :exit_grouping, :counter_species, :allow_shed_species)
        if haskey(kwargs, k_prob)
            throw(ArgumentError("Keyword `:$k_prob` is a `SellkeProblem` construction option and cannot be overridden in `solve(prob, $(typeof(alg)))`; use `remake(prob; $k_prob = ...)` or construct a new `SellkeProblem`."))
        end
    end
    if haskey(kwargs, :interventions) && kwargs[:interventions] !== nothing
        ivs_kw = kwargs[:interventions]
        has_iv_kw = ivs_kw isa Sellke.InterventionProgram ? !isempty(ivs_kw.atoms) :
                    (ivs_kw isa Sellke.ScheduledIntervention ? true : !isempty(ivs_kw))
        has_iv_kw &&
            throw(ArgumentError("Scheduled `interventions` are not supported by `JumpProcesses` aggregators; use `SellkeHybrid()` or `SellkeDiscrete()`."))
    end
    if haskey(kwargs, :noise) && kwargs[:noise] !== nothing
        throw(ArgumentError("Custom Sellke `noise` tapes (e.g., `QMCSellkeNoise` / `GaussianSellkeNoise`) are not consumed by `JumpProcesses` aggregators; use a Sellke solver or pass `rng` / `seed`."))
    end
    if rng === nothing && seed === nothing && !(prob.noise isa Sellke.SellkeNoise)
        throw(ArgumentError("`prob.noise` (`$(typeof(prob.noise))`) is not a standard PRNG `SellkeNoise` tape and cannot be consumed by `JumpProcesses` aggregators; use a Sellke solver or pass explicit `rng` / `seed`."))
    end
    save_ev_eff = haskey(kwargs, :save_events) ? kwargs[:save_events] : get(prob.kwargs, :save_events, false)
    save_tt_eff = haskey(kwargs, :save_transmission_tree) ? kwargs[:save_transmission_tree] : get(prob.kwargs, :save_transmission_tree, false)
    maxev_eff = haskey(kwargs, :maxevents) ? kwargs[:maxevents] : get(prob.kwargs, :maxevents, nothing)
    if save_tt_eff === true
        throw(ArgumentError("`save_transmission_tree = true` is not supported by `JumpProcesses` aggregators; use `SellkeIndividual()`, `SellkeNetwork()`, or `SellkeDiscrete()`."))
    end
    if save_ev_eff === true
        throw(ArgumentError("`save_events = true` is not supported by `JumpProcesses` aggregators; use `SellkeIndividual()`, `SellkeOrderStat()`, `SellkeHybrid()`, or `SellkeDiscrete()`."))
    end
    if maxev_eff !== nothing
        throw(ArgumentError("`maxevents` is not supported by `JumpProcesses` aggregators; use `SellkeIndividual()`, `SellkeOrderStat()`, `SellkeHybrid()`, or `SellkeDiscrete()`."))
    end
    rep_eff = haskey(kwargs, :replicate) && kwargs[:replicate] !== nothing ? kwargs[:replicate] : nothing
    use_rng = if rng !== nothing
        rng
    elseif seed !== nothing || rep_eff !== nothing
        s_u = seed !== nothing ? (seed % UInt64) : Sellke._noise_seed(prob.noise)
        r_u = rep_eff !== nothing ? (rep_eff % UInt64) : Sellke._noise_replicate(prob.noise)
        Random.Xoshiro(s_u ⊻ (r_u * 0x9e3779b97f4a7c15))
    else
        Random.Xoshiro(Sellke._noise_seed(prob.noise) ⊻ (Sellke._noise_replicate(prob.noise) * 0x9e3779b97f4a7c15))
    end
    kw_dict = Dict{Symbol, Any}()
    for (k, v) in pairs(prob.kwargs)
        k in sellke_only_kws && continue
        kw_dict[k] = v
    end
    for (k, v) in kwargs
        k in sellke_only_kws && continue
        kw_dict[k] = v
    end
    merged_kw = (; kw_dict...)
    has_saveat = haskey(merged_kw, :saveat) && merged_kw[:saveat] !== nothing
    sp_use = save_positions !== nothing ? save_positions : (has_saveat ? (false, false) : (true, true))
    jprob = JumpProcesses.JumpProblem(prob, alg;
                                      expand_erlang = expand_erlang,
                                      approximate = approximate,
                                      max_stages = max_stages,
                                      continuous_flow = continuous_flow,
                                      force_counts = force_counts,
                                      save_positions = sp_use)
    return SciMLBase.solve(jprob, stepper; rng = use_rng, merged_kw...)
end

function __init__()
    Sellke._JUMP_BACKEND[] = _to_jump_problem_impl
    Sellke._JUMP_TYPE_REF[] = JumpProcesses.JumpProblem
end

end # module SellkeJumpProcessesExt
