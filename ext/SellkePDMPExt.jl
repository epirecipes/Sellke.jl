module SellkePDMPExt

using Sellke
using PiecewiseDeterministicMarkovProcesses

"""
    to_pdmp_problem(prob::Sellke.SellkeProblem;
                    continuous_flow = nothing,
                    expand_erlang = false,
                    approximate = :none,
                    max_stages = 50,
                    force_counts = false,
                    phantom_rate = 0.0)

Optional interoperability bridge converting a `SellkeProblem` (+ optional
`ContinuousFlow`) into a `PiecewiseDeterministicMarkovProcesses.PDMPProblem`
mapping cleanly onto its `(F!, R, Delta!)` API (ADR-007).

Set `phantom_rate > 0` to append a zero-stoichiometry phantom null-jump channel
that prevents `PDMP.CHV` division-by-zero when epidemic extinction (`I == 0`)
is reached.
"""
function _to_pdmp_problem_impl(prob::Sellke.SellkeProblem;
                               continuous_flow::Union{Nothing, Sellke.ContinuousFlow} = nothing,
                               expand_erlang::Bool = false,
                               approximate::Symbol = :none,
                               max_stages::Int = 50,
                               force_counts::Bool = false,
                               phantom_rate::Float64 = 0.0,
                               upper_bound = nothing)
    (isfinite(phantom_rate) && phantom_rate >= 0.0) ||
        throw(ArgumentError("`phantom_rate` must be finite and >= 0; got $phantom_rate."))

    eff_cf = Sellke._resolve_problem_flow(prob, continuous_flow)
    tr = Sellke._analyze_conversion_traits(prob; continuous_flow = eff_cf)
    Sellke._validate_conversion_common(prob, tr, "PDMPProblem";
                                       exact_target = true,
                                       expand_erlang = expand_erlang,
                                       approximate = approximate,
                                       force_counts = force_counts,
                                       allow_heterogeneity = false,
                                       allow_continuous_flow = true)

    low = Sellke._lower_to_markov_system(prob; expand_erlang = expand_erlang,
                                         approximate = approximate,
                                         max_stages = max_stages, for_fluid = false)
    if (!isempty(low.stage_map) || any(<=(0), low.orig_rx_idxs)) && eff_cf !== nothing && eff_cf.jump_affect! !== nothing
        throw(ArgumentError("Cannot combine `ContinuousFlow` with `jump_affect!` and `expand_erlang = true` because Erlang stage expansion renumbers reactions; use `SellkeHybrid(...)` directly."))
    end
    prob_low = low.expanded ?
        Sellke.SellkeProblem(low.rn, low.u0_pairs, prob.tspan, low.p_pairs; equivalence = :counts) :
        prob

    rep_low = prob_low.report
    adapted = rep_low.structural.adapted
    cp = Sellke._get_cached_propensities(rep_low)
    n_sp = length(adapted.species)
    n_rx = length(adapted.reactions)
    has_phantom = phantom_rate > 0.0
    n_ch = n_rx + (has_phantom ? 1 : 0)
    is_exp = low.expanded
    stage_to_orig = low.stage_to_orig
    n_orig = low.n_orig

    nu = zeros(Int, n_ch, n_sp)
    rx_subs = Vector{Vector{Pair{Int, Int}}}(undef, n_rx)
    for (r_idx, rx) in enumerate(adapted.reactions)
        rx_subs[r_idx] = rx.substrates
        for (si, dn) in rx.net
            nu[r_idx, si] = dn
        end
    end

    rx_gid = zeros(Int, n_rx)
    hm = eff_cf === nothing ? nothing : eff_cf.hazard_multiplier
    if hm !== nothing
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

    xc0 = eff_cf === nothing ? [0.0] : copy(eff_cf.u0)
    xd0 = copy(low.u0_vec)
    if hm !== nothing
        xd0_cf = is_exp ? Sellke._project_expanded_state!(zeros(Float64, n_orig), xd0, stage_to_orig) : Float64.(xd0)
        t0_hm = Float64(prob.tspan[1])
        checked_gids = Set{Int}()
        for g_r in rx_gid
            (g_r > 0 && !(g_r in checked_gids)) || continue
            push!(checked_gids, g_r)
            mv0 = Float64(hm(xc0, xd0_cf, g_r, t0_hm))
            if !isfinite(mv0) || mv0 < -1e-12
                throw(DomainError(mv0, "ContinuousFlow hazard_multiplier returned invalid initial value $mv0 at t=$t0_hm for group $g_r."))
            end
        end
    end

    n_xc = length(xc0)
    @inline _user_xc(v) = length(v) == n_xc ? v : @view(v[1:n_xc])

    function F!(dxc, xc, xd, parms, t)
        dxc_u = _user_xc(dxc)
        xc_u = _user_xc(xc)
        if eff_cf === nothing
            fill!(dxc_u, 0.0)
        elseif is_exp
            xd_o = Vector{eltype(xd)}(undef, n_orig)
            Sellke._project_expanded_state!(xd_o, xd, stage_to_orig)
            eff_cf.f!(dxc_u, xc_u, xd_o, t)
        else
            eff_cf.f!(dxc_u, xc_u, xd, t)
        end
        return nothing
    end

    t_hi_prob = Float64(prob.tspan[2])

    function R(rate, xc, xd, parms, t, issum::Bool)
        # Write directly into caller-provided `rate` slice: zero allocation!
        cp(@view(rate[1:n_rx]), xd, t)
        xc_u = _user_xc(xc)
        xd_cf = if is_exp && (hm !== nothing || upper_bound !== nothing)
            xd_o = Vector{eltype(xd)}(undef, n_orig)
            Sellke._project_expanded_state!(xd_o, xd, stage_to_orig)
            xd_o
        else
            xd
        end
        tot = 0.0
        @inbounds for r in 1:n_rx
            enabled_r = true
            for (si, st) in rx_subs[r]
                if xd[si] < st
                    enabled_r = false
                    break
                end
            end
            if !enabled_r
                rate[r] = 0.0
                continue
            end
            rv_raw = rate[r]
            if !isfinite(rv_raw) || rv_raw < -1e-12
                throw(DomainError(rv_raw, "Reaction propensity for reaction $r returned invalid value $rv_raw at t=$t."))
            end
            rv = rv_raw > 0.0 ? rv_raw : 0.0
            if hm !== nothing && rx_gid[r] > 0
                mv = Float64(hm(xc_u, xd_cf, rx_gid[r], t))
                is_flow_hm = hm isa Sellke._FlowHazardMult
                neg_tol = is_flow_hm ? 1e-6 : 1e-12
                in_horizon = Float64(t) <= t_hi_prob
                if !isfinite(mv) || ((!is_flow_hm || (!issum && in_horizon)) && mv < -neg_tol)
                    throw(DomainError(mv, "ContinuousFlow hazard_multiplier returned invalid value $mv at t=$t for group $(rx_gid[r])."))
                end
                rv = mv > 0.0 ? rv * mv : 0.0
            end
            rate[r] = rv
            tot += rv
        end
        if has_phantom
            rate[n_ch] = phantom_rate
            tot += phantom_rate
        end
        if upper_bound !== nothing
            ub = Float64(upper_bound(xc_u, xd_cf, t)) + (has_phantom ? phantom_rate : 0.0)
            return issum ? (tot, ub) : (0.0, ub)
        end
        return issum ? tot : 0.0
    end

    ja! = eff_cf === nothing ? nothing : eff_cf.jump_affect!
    if ja! === nothing
        return PiecewiseDeterministicMarkovProcesses.PDMPProblem(F!, R, nu, xc0, xd0, nothing, prob.tspan)
    else
        orig_rx_idxs = low.orig_rx_idxs
        function Delta!(xc, xd, parms, t, ind_reaction::Int)
            if ind_reaction <= n_rx
                @inbounds for si in 1:n_sp
                    xd[si] += nu[ind_reaction, si]
                end
                ja!(_user_xc(xc), xd, orig_rx_idxs[ind_reaction], t)
            end
            return nothing
        end
        return PiecewiseDeterministicMarkovProcesses.PDMPProblem(F!, R, Delta!, n_ch, xc0, xd0, nothing, prob.tspan)
    end
end

function __init__()
    Sellke._PDMP_BACKEND[] = _to_pdmp_problem_impl
    Sellke._PDMP_TYPE_REF[] = PiecewiseDeterministicMarkovProcesses.PDMPProblem
end

end # module SellkePDMPExt
