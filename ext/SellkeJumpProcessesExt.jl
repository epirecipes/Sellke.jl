module SellkeJumpProcessesExt

using Sellke
using JumpProcesses
using SciMLBase

function _build_jump_problem(prob::Sellke.SellkeProblem,
                             aggregator::JumpProcesses.AbstractAggregatorAlgorithm;
                             expand_erlang::Bool = false,
                             approximate::Symbol = :none,
                             max_stages::Int = 50,
                             continuous_flow::Union{Nothing, Sellke.ContinuousFlow} = nothing,
                             force_counts::Bool = false,
                             save_positions::Tuple{Bool, Bool} = (false, false),
                             kwargs...)
    tr = Sellke._analyze_conversion_traits(prob; continuous_flow = continuous_flow)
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

    if continuous_flow === nothing
        return JumpProcesses.JumpProblem(low.rn, low.u0_pairs, prob.tspan, low.p_pairs;
                                         aggregator = aggregator,
                                         save_positions = save_positions,
                                         kwargs...)
    end

    # Coupled continuous ODE + VariableRateJump PDMP in SciML
    prob_low = low.expanded ?
        Sellke.SellkeProblem(low.rn, low.u0_pairs, prob.tspan, low.p_pairs; equivalence = :counts) :
        prob
    rep_low = prob_low.report
    ad_low = rep_low.structural.adapted
    cp = Sellke._get_cached_propensities(rep_low)
    n_sp = length(ad_low.species)
    n_rx = length(ad_low.reactions)
    n_xc = length(continuous_flow.u0)

    rx_gid = zeros(Int, n_rx)
    if continuous_flow.hazard_multiplier !== nothing
        dp = Sellke._get_cached_driven_plan(rep_low, prob.exit_grouping)
        for (g_id, grp) in enumerate(dp.groups)
            for r_idx in grp.rx_idxs
                rx_gid[r_idx] = g_id
            end
        end
    end

    u0_full = vcat(Float64.(low.u0_vec), copy(continuous_flow.u0))
    cf_f! = continuous_flow.f!
    function _pdmp_ode!(du, u, p, t)
        @inbounds for i in 1:n_sp
            du[i] = 0.0
        end
        xd = @view u[1:n_sp]
        xc = @view u[(n_sp + 1):(n_sp + n_xc)]
        dxc = @view du[(n_sp + 1):(n_sp + n_xc)]
        cf_f!(dxc, xc, xd, t)
        return nothing
    end
    ode_prob = SciMLBase.ODEProblem(_pdmp_ode!, u0_full, prob.tspan)

    hm = continuous_flow.hazard_multiplier
    ja! = continuous_flow.jump_affect!
    rates_buf = Vector{Float64}(undef, n_rx)
    vrjs = JumpProcesses.VariableRateJump[]
    for r_idx in 1:n_rx
        net_r = ad_low.reactions[r_idx].net
        gid_r = rx_gid[r_idx]
        rate_fn = (u, p, t) -> begin
            xd = @view u[1:n_sp]
            cp(rates_buf, xd, t)
            rv = max(0.0, rates_buf[r_idx])
            if hm !== nothing && gid_r > 0
                xc = @view u[(n_sp + 1):(n_sp + n_xc)]
                rv *= Float64(hm(xc, xd, gid_r, t))
            end
            return rv
        end
        affect_fn! = integrator -> begin
            @inbounds for (si, dn) in net_r
                integrator.u[si] += dn
            end
            if ja! !== nothing
                xd = @view integrator.u[1:n_sp]
                xc = @view integrator.u[(n_sp + 1):(n_sp + n_xc)]
                ja!(xc, xd, r_idx, integrator.t)
            end
            return nothing
        end
        push!(vrjs, JumpProcesses.VariableRateJump(rate_fn, affect_fn!))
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

Base.convert(::Type{JumpProcesses.JumpProblem}, prob::Sellke.SellkeProblem) =
    JumpProcesses.JumpProblem(prob)

function _to_jump_problem_impl(prob::Sellke.SellkeProblem, aggregator = nothing; kwargs...)
    agg = aggregator === nothing ? JumpProcesses.SortingDirect() : aggregator
    return JumpProcesses.JumpProblem(prob, agg; kwargs...)
end

"""
    SciMLBase.solve(prob::SellkeProblem, alg::JumpProcesses.AbstractAggregatorAlgorithm;
                    expand_erlang = false, approximate = :none, max_stages = 50,
                    force_counts = false, save_positions = (true, true),
                    stepper = JumpProcesses.SSAStepper(), kwargs...)

Convert `prob` into a `JumpProcesses.JumpProblem` with aggregator `alg` and
solve it using `stepper` (default `SSAStepper()` for autonomous pure-jump CTMCs).
"""
function SciMLBase.solve(prob::Sellke.SellkeProblem,
                         alg::JumpProcesses.AbstractAggregatorAlgorithm;
                         expand_erlang::Bool = false,
                         approximate::Symbol = :none,
                         max_stages::Int = 50,
                         continuous_flow::Union{Nothing, Sellke.ContinuousFlow} = nothing,
                         force_counts::Bool = false,
                         save_positions::Tuple{Bool, Bool} = (true, true),
                         stepper = JumpProcesses.SSAStepper(),
                         kwargs...)
    tr = Sellke._analyze_conversion_traits(prob; continuous_flow = continuous_flow)
    if stepper isa JumpProcesses.SSAStepper && (tr.time_dependent || continuous_flow !== nothing)
        throw(ArgumentError("`SSAStepper()` cannot integrate time-varying `VariableRateJump`s or `ContinuousFlow`. Pass an ODE solver via `stepper = Tsit5()`, convert with `JumpProblem(prob, alg)`, or solve with `SellkeHybrid(...)`."))
    end
    jprob = JumpProcesses.JumpProblem(prob, alg;
                                      expand_erlang = expand_erlang,
                                      approximate = approximate,
                                      max_stages = max_stages,
                                      continuous_flow = continuous_flow,
                                      force_counts = force_counts,
                                      save_positions = save_positions)
    return SciMLBase.solve(jprob, stepper; kwargs...)
end

function __init__()
    Sellke._JUMP_BACKEND[] = _to_jump_problem_impl
    Sellke._JUMP_TYPE_REF[] = JumpProcesses.JumpProblem
end

end # module SellkeJumpProcessesExt
