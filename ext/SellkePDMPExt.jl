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

    tr = Sellke._analyze_conversion_traits(prob; continuous_flow = continuous_flow)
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
    if low.expanded && continuous_flow !== nothing && continuous_flow.jump_affect! !== nothing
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
    for (r_idx, rx) in enumerate(adapted.reactions)
        for (si, dn) in rx.net
            nu[r_idx, si] = dn
        end
    end

    rx_gid = zeros(Int, n_rx)
    hm = continuous_flow === nothing ? nothing : continuous_flow.hazard_multiplier
    if hm !== nothing
        dp = Sellke._get_cached_driven_plan(rep_low, prob.exit_grouping)
        for (g_id, grp) in enumerate(dp.groups)
            for r_idx in grp.rx_idxs
                rx_gid[r_idx] = g_id
            end
        end
    end

    xc0 = continuous_flow === nothing ? [0.0] : copy(continuous_flow.u0)
    xd0 = copy(low.u0_vec)

    function F!(dxc, xc, xd, parms, t)
        if continuous_flow === nothing
            fill!(dxc, 0.0)
        elseif is_exp
            xd_o = zeros(Float64, n_orig)
            Sellke._project_expanded_state!(xd_o, xd, stage_to_orig)
            continuous_flow.f!(dxc, xc, xd_o, t)
        else
            continuous_flow.f!(dxc, xc, xd, t)
        end
        return nothing
    end

    function R(rate, xc, xd, parms, t, issum::Bool)
        # Write directly into caller-provided `rate` slice: zero allocation & 100% thread-safe!
        cp(@view(rate[1:n_rx]), xd, t)
        xd_cf = if is_exp && (hm !== nothing || upper_bound !== nothing)
            xd_o = zeros(Float64, n_orig)
            Sellke._project_expanded_state!(xd_o, xd, stage_to_orig)
            xd_o
        else
            xd
        end
        tot = 0.0
        @inbounds for r in 1:n_rx
            rv = max(0.0, rate[r])
            if hm !== nothing && rx_gid[r] > 0
                rv *= Float64(hm(xc, xd_cf, rx_gid[r], t))
            end
            rate[r] = rv
            tot += rv
        end
        if has_phantom
            rate[n_ch] = phantom_rate
            tot += phantom_rate
        end
        if upper_bound !== nothing
            ub = Float64(upper_bound(xc, xd_cf, t)) + (has_phantom ? phantom_rate : 0.0)
            return issum ? (tot, ub) : (0.0, ub)
        end
        return issum ? tot : 0.0
    end

    ja! = continuous_flow === nothing ? nothing : continuous_flow.jump_affect!
    if ja! === nothing
        return PiecewiseDeterministicMarkovProcesses.PDMPProblem(F!, R, nu, xc0, xd0, nothing, prob.tspan)
    else
        function Delta!(xc, xd, parms, t, ind_reaction::Int)
            if ind_reaction <= n_rx
                @inbounds for si in 1:n_sp
                    xd[si] += nu[ind_reaction, si]
                end
                ja!(xc, xd, ind_reaction, t)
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
