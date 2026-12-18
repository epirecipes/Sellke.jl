# ===========================================================================
# Problem Converters & Target Compatibility Inspection
# ===========================================================================
#
# Provides:
#   - `convertible_types(prob; ...)` -> `ConversionReport` (inspect & display
#     all target problem types a `SellkeProblem` can be converted to, with
#     exactness status, required options, package availability, and reasons)
#   - `can_convert(prob, target; ...)` -> `Bool`
#   - Shared Erlang linear-chain & Markovian surrogate `ReactionSystem` lowering
#   - Core converters (zero extra dependencies):
#       * `ODEProblem(prob; ...)` / `to_ode_problem`
#       * `SDEProblem(prob; ...)` / `to_sde_problem`
#       * `DiscreteProblem(prob; ...)` / `to_discrete_problem` (O(1)-in-N
#         vectorized chain-binomial / multinomial discrete-time simulator)
#       * `SellkeChainBinomial` (built-in solver for `DiscreteProblem` & `SellkeProblem`)
#   - Extension hooks:
#       * `to_jump_problem(prob, aggregator; ...)` & `JumpProblem(prob, ...)`
#         via `ext/SellkeJumpProcessesExt.jl`
#       * `to_pdmp_problem(prob; ...)` via `ext/SellkePDMPExt.jl`

const _JUMP_BACKEND = Ref{Any}(nothing)
const _JUMP_TYPE_REF = Ref{Any}(:JumpProblem)
const _PDMP_TYPE_REF = Ref{Any}(:PDMPProblem)

# ---------------------------------------------------------------------------
# ConversionCandidate & ConversionReport
# ---------------------------------------------------------------------------

"""
    ConversionCandidate

Describes whether and how a `SellkeProblem` can be converted to a single target
problem type (`:JumpProblem`, `:ODEProblem`, `:SDEProblem`, `:DiscreteProblem`,
or `:PDMPProblem`).

Fields:
- `target::Symbol`: canonical target name
- `target_type::Any`: concrete Julia `DataType` when available, else `Symbol`
- `status::Symbol`: `:exact`, `:exact_erlang`, `:approximate`, or `:unsupported`
- `available::Bool`: `true` if the target constructor is loaded in this session
- `requires_package::Union{Nothing, String}`: optional package needed to load the extension
- `requires_option::Union{Nothing, String}`: keyword option needed (e.g. `"expand_erlang = true"`)
- `notes::String`: concise summary of mathematical semantics and performance
- `reasons::Vector{String}`: blocking reasons (if `:unsupported`) or caveats
"""
struct ConversionCandidate
    target::Symbol
    target_type::Any
    status::Symbol
    available::Bool
    requires_package::Union{Nothing, String}
    requires_option::Union{Nothing, String}
    notes::String
    reasons::Vector{String}
end

"""
    ConversionReport

Structured report returned by `convertible_types(prob::SellkeProblem; ...)`.
Pretty-prints a summary of all target problem types to which `prob` can (or
cannot) be converted, including exactness status, package availability,
required options, and blocking reasons or caveats.
"""
struct ConversionReport
    prob::SellkeProblem
    candidates::Vector{ConversionCandidate}
    model_traits::NamedTuple
end

Base.length(rep::ConversionReport) = length(rep.candidates)
Base.iterate(rep::ConversionReport, state...) = iterate(rep.candidates, state...)

function _normalize_target_symbol(target)::Symbol
    if target isa Symbol
        return target
    elseif target isa Type
        nm = nameof(target)
        return nm
    else
        throw(ArgumentError("Expected a target `Symbol` or `Type` (e.g. `:JumpProblem`, `ODEProblem`); got `$(typeof(target))`."))
    end
end

function Base.getindex(rep::ConversionReport, target::Union{Symbol, Type})
    sym = _normalize_target_symbol(target)
    idx = findfirst(c -> c.target === sym, rep.candidates)
    idx === nothing && throw(KeyError(target))
    return rep.candidates[idx]
end

function Base.in(target::Union{Symbol, Type}, rep::ConversionReport)::Bool
    sym = _normalize_target_symbol(target)
    idx = findfirst(c -> c.target === sym, rep.candidates)
    return idx !== nothing && rep.candidates[idx].status !== :unsupported
end

"""
    exact_targets(rep::ConversionReport) -> Vector{ConversionCandidate}

Return all candidates in `rep` whose conversion is mathematically exact
(`status === :exact` or `status === :exact_erlang`).
"""
exact_targets(rep::ConversionReport) =
    [c for c in rep.candidates if c.status === :exact || c.status === :exact_erlang]

"""
    approximate_targets(rep::ConversionReport) -> Vector{ConversionCandidate}

Return all candidates in `rep` whose conversion is approximate
(`status === :approximate`).
"""
approximate_targets(rep::ConversionReport) =
    [c for c in rep.candidates if c.status === :approximate]

"""
    can_convert(prob::SellkeProblem, target;
                continuous_flow = nothing,
                contact = WellMixed(),
                allow_approximate::Bool = true) -> Bool

Return `true` if `prob` can be converted to `target` (e.g. `JumpProblem`,
`:JumpProblem`, `ODEProblem`, `SDEProblem`, `DiscreteProblem`, `:PDMPProblem`)
as reported by [`convertible_types`](@ref).

When `allow_approximate = true` (default), returns `true` for `:exact`,
`:exact_erlang`, and `:approximate` targets (such as fluid `ODEProblem`/`SDEProblem`
— including non-Erlang models whose fluid ODE/SDE approximation uses moment-matched
mean exit rates — or Erlang-expanded `DiscreteProblem` via `expand_erlang = true`).
Stochastic targets (e.g. `JumpProblem`, `:PDMPProblem`) for non-Erlang distributions
that require an explicit `approximate = :erlang` or `approximate = :markov_surrogate`
override in `convert(...)` are reported as `:unsupported` by default. Set
`allow_approximate = false` to require an exact (`:exact` or `:exact_erlang`)
conversion.
"""
function can_convert(prob::SellkeProblem, target::Union{Symbol, Type};
                     continuous_flow = nothing,
                     contact::AbstractContactStructure = WellMixed(),
                     allow_approximate::Bool = true)::Bool
    rep = convertible_types(prob; continuous_flow = continuous_flow, contact = contact,
                            include_approximate = true, include_unsupported = true)
    sym = _normalize_target_symbol(target)
    idx = findfirst(c -> c.target === sym, rep.candidates)
    idx === nothing && return false
    st = rep.candidates[idx].status
    if allow_approximate
        return st !== :unsupported
    else
        return st === :exact || st === :exact_erlang
    end
end

function _status_label(st::Symbol)::String
    st === :exact        && return "exact"
    st === :exact_erlang && return "exact (Erlang)"
    st === :approximate  && return "approximate"
    return "unsupported"
end

function Base.show(io::IO, rep::ConversionReport)
    ad = rep.prob.report.structural.adapted
    tr = rep.model_traits
    println(io, "Sellke ConversionReport")
    println(io, "  model       : $(length(ad.species)) species, $(length(ad.reactions)) reactions (Sellke level: :$(rep.prob.report.level), equivalence: :$(rep.prob.equivalence))")
    flags = String[]
    tr.has_nonexp             && push!(flags, tr.erlang_expandable_stochastic ? "non-exp (exact Erlang)" : (tr.erlang_expandable_fluid ? "non-exp (fluid Erlang)" : "non-exp"))
    !tr.has_nonexp            && push!(flags, "Markovian")
    tr.time_dependent         && push!(flags, "time-varying")
    tr.has_heterogeneity      && push!(flags, "heterogeneous")
    tr.has_infectivity_kernel && push!(flags, "@infectivity")
    tr.has_susceptibility_kernel && push!(flags, "@susceptibility")
    tr.has_continuous_flow    && push!(flags, "ContinuousFlow")
    tr.has_interventions      && push!(flags, "interventions")
    !(tr.contact_type === WellMixed) && push!(flags, string(nameof(tr.contact_type)))
    tr.non_fresh_ic_on_nonexp && push!(flags, "non-:fresh IC")
    println(io, "  traits      : ", join(flags, ", "))
    println(io, "  targets:")
    for c in rep.candidates
        st_str = rpad(_status_label(c.status), 15)
        nm_str = rpad(string(c.target), 17)
        pkg_str = if c.available
            "[ready]"
        elseif c.requires_package !== nothing
            "[load $(c.requires_package)]"
        else
            "[unavailable]"
        end
        opt_str = c.requires_option === nothing ? "" : " (via $(c.requires_option))"
        println(io, "    ", nm_str, " ", st_str, " ", rpad(pkg_str, 42), opt_str)
        if !isempty(c.notes)
            println(io, "        ", c.notes)
        end
        for r in c.reasons
            prefix = c.status === :unsupported ? "x " : "! "
            println(io, "        ", prefix, r)
        end
    end
end

# ---------------------------------------------------------------------------
# Internal Trait & Erlang Expandability Analysis
# ---------------------------------------------------------------------------

function _is_exact_erlang(d::UnivariateDistribution)
    if d isa Exponential
        r = 1.0 / Float64(Distributions.scale(d))
        if isfinite(r) && r > 0.0
            return (ok = true, k = 1, rate = r)
        end
        return (ok = false, k = 0, rate = 0.0)
    elseif d isa Erlang
        k = Int(Distributions.shape(d))
        θ = Float64(Distributions.scale(d))
        if k >= 1 && isfinite(θ) && θ > 0.0
            r = 1.0 / θ
            if isfinite(r) && r > 0.0
                return (ok = true, k = k, rate = r)
            end
        end
        return (ok = false, k = 0, rate = 0.0)
    elseif d isa Gamma
        kf = Float64(Distributions.shape(d))
        θ = Float64(Distributions.scale(d))
        if isfinite(kf) && kf >= 1.0 && kf < 9.0e15
            kr = round(Int, kf)
            if kr >= 1 && isapprox(kf, Float64(kr); atol = 1e-12, rtol = 0.0) &&
               isfinite(θ) && θ > 0.0
                r = 1.0 / θ
                if isfinite(r) && r > 0.0
                    return (ok = true, k = kr, rate = r)
                end
            end
        end
        return (ok = false, k = 0, rate = 0.0)
    end
    return (ok = false, k = 0, rate = 0.0)
end

function _dist_cv2_safe(d::UnivariateDistribution, μ::Float64)::Float64
    if d isa Distributions.Dirac
        return 0.0
    elseif d isa Distributions.Exponential
        return 1.0
    elseif d isa Distributions.Gamma || d isa Distributions.Erlang
        return 1.0 / Float64(Distributions.shape(d))
    elseif d isa Distributions.Weibull
        α = Float64(Distributions.shape(d))
        # R24-H11: Avoid catastrophic loggamma cancellation for large shape α (which produced cv2 < 0 -> k = 1)
        if α > 1e4
            inv_a = 1.0 / α
            return (π * π / 6.0) * (inv_a * inv_a)
        end
        g1 = SpecialFunctions.loggamma(1.0 + 1.0 / α)
        g2 = SpecialFunctions.loggamma(1.0 + 2.0 / α)
        return max(0.0, expm1(g2 - 2.0 * g1))
    elseif d isa Distributions.LogNormal
        # R24-H1: Distributions.scale(::LogNormal) does not exist in Distributions 0.25; use d.σ
        σ = Float64(d.σ)
        return expm1(σ * σ)
    elseif d isa Distributions.InverseGaussian
        return Float64(d.μ) / Float64(d.λ)
    elseif d isa Distributions.Uniform
        a = Float64(Distributions.minimum(d))
        b = Float64(Distributions.maximum(d))
        m = max(abs(a), abs(b))
        m == 0.0 && return 0.0
        as, bs = a / m, b / m
        s = as + bs
        s == 0.0 && return Inf
        diff = bs - as
        return (diff * diff) / (3.0 * s * s)
    end
    v = _dist_var_safe(d)
    if !isfinite(v) || v < 0.0
        return Inf
    elseif v == 0.0
        return 0.0
    end
    sd = sqrt(v)
    r = sd / μ
    return r * r
end

function _moment_matched_erlang(d::UnivariateDistribution; max_stages::Int = 50)
    ex = _is_exact_erlang(d)
    ex.ok && return (k = ex.k, rate = ex.rate, exact = true)
    μ = _dist_mean_safe(d)
    (isfinite(μ) && μ > 0.0) ||
        throw(ArgumentError("Cannot approximate distribution `$d` with an Erlang chain: requires finite positive mean (got $μ)."))
    cv2 = _dist_cv2_safe(d, μ)
    k = if !isfinite(cv2) || cv2 < 0.0
        1
    elseif cv2 == 0.0
        max(1, max_stages)
    else
        ratio = 1.0 / cv2
        (!isfinite(ratio) || ratio >= max_stages) ? max(1, max_stages) : clamp(round(Int, ratio), 1, max(1, max_stages))
    end
    rate = Float64(k) / μ
    (isfinite(rate) && rate > 0.0) ||
        throw(ArgumentError("Cannot approximate distribution `$d` with an Erlang($k) chain: resulting stage rate $rate is non-finite or non-positive."))
    return (k = k, rate = rate, exact = false)
end

struct _BranchChainPlan
    k::Int
    rate::Float64
    prob::Float64
    dest::Union{Int, Nothing}
    rx_idx::Int
end

struct _CompartmentExpansionPlan
    species_idx::Int
    mode::Symbol                         # :unchanged, :single_chain, :multi_branch_chains, :markov_surrogate
    # For :single_chain (covers single Gamma/Erlang, competing Gamma+Exp, shared-dist @branch)
    k::Int
    stage_rate::Float64
    terminal_dests::Vector{Union{Int, Nothing}}
    terminal_probs::Vector{Float64}
    terminal_rx_idxs::Vector{Int}
    # Competing exponential exits applied to EVERY stage
    exp_exit_dests::Vector{Union{Int, Nothing}}
    exp_exit_rates::Vector{Float64}
    exp_exit_rx_idxs::Vector{Int}
    # For :multi_branch_chains (distinct Erlang branches in @branch / :composite)
    branches::Vector{_BranchChainPlan}
    # For :markov_surrogate (and exact all-Exponential with_sellke overrides)
    surrogate_dests::Vector{Union{Int, Nothing}}
    surrogate_rates::Vector{Float64}
    surrogate_rx_idxs::Vector{Int}
    exact_stochastic::Bool
    exact_fluid::Bool
    reason::String
end

@inline function _is_finite_exp(d::UnivariateDistribution)::Bool
    d isa Exponential || return false
    r = 1.0 / Float64(Distributions.scale(d))
    return isfinite(r) && r > 0.0
end

function _analyze_compartment_expansion(spec::CompiledAutonomousExit, u0_count::Int,
                                        sp_name::Symbol;
                                        expand_erlang::Bool = false,
                                        approximate::Symbol = :none,
                                        max_stages::Int = 50)::_CompartmentExpansionPlan
    if spec.policy === :absorbing || spec.policy === :markov
        return _CompartmentExpansionPlan(
            spec.species_idx, :unchanged, 1, 0.0,
            Union{Int, Nothing}[], Float64[], Int[],
            Union{Int, Nothing}[], Float64[], Int[],
            _BranchChainPlan[],
            Union{Int, Nothing}[], Float64[], Int[],
            true, true, "",
        )
    end

    # Collect exponential vs non-exponential exits
    if spec.policy === :competing
        exp_dests = Union{Int, Nothing}[]
        exp_rates = Float64[]
        exp_rxs = Int[]
        nonexp_idxs = Int[]
        for i in eachindex(spec.dists)
            d = spec.dists[i]
            if _is_finite_exp(d)
                push!(exp_dests, spec.dest_idxs[i])
                push!(exp_rates, 1.0 / Float64(Distributions.scale(d)))
                push!(exp_rxs, spec.rx_idxs[i])
            else
                push!(nonexp_idxs, i)
            end
        end
        if isempty(nonexp_idxs)
            # Emit compiled exponential rates (preserves with_sellke Exponential rate overrides!)
            return _CompartmentExpansionPlan(
                spec.species_idx, :markov_surrogate, 1, 0.0,
                Union{Int, Nothing}[], Float64[], Int[],
                Union{Int, Nothing}[], Float64[], Int[],
                _BranchChainPlan[],
                exp_dests, exp_rates, exp_rxs,
                true, true, "",
            )
        elseif length(nonexp_idxs) == 1
            idx = nonexp_idxs[1]
            d = spec.dists[idx]
            er = _is_exact_erlang(d)
            if approximate === :markov_surrogate && !expand_erlang
                sr = surrogate_rates_competing(spec.dists)
                if any(r -> !isfinite(r) || r < 0.0, sr.rates)
                    throw(ArgumentError("Cannot build Markovian surrogate for compartment `$sp_name`: surrogate exit rate is non-finite or negative ($(sr.rates)) (e.g. zero-mean `Dirac(0.0)` dwell has infinite exit rate)."))
                end
                return _CompartmentExpansionPlan(
                    spec.species_idx, :markov_surrogate, 1, 0.0,
                    Union{Int, Nothing}[], Float64[], Int[],
                    Union{Int, Nothing}[], Float64[], Int[],
                    _BranchChainPlan[],
                    copy(spec.dest_idxs), sr.rates, copy(spec.rx_idxs),
                    false, false,
                    "Compartment `$sp_name` dwell `$d` replaced by moment-matched Markov surrogate.",
                )
            elseif er.ok
                return _CompartmentExpansionPlan(
                    spec.species_idx, :single_chain, er.k, er.rate,
                    Union{Int, Nothing}[spec.dest_idxs[idx]], [1.0], Int[spec.rx_idxs[idx]],
                    exp_dests, exp_rates, exp_rxs,
                    _BranchChainPlan[],
                    Union{Int, Nothing}[], Float64[], Int[],
                    true, true, "",
                )
            elseif approximate === :erlang
                me = _moment_matched_erlang(d; max_stages = max_stages)
                return _CompartmentExpansionPlan(
                    spec.species_idx, :single_chain, me.k, me.rate,
                    Union{Int, Nothing}[spec.dest_idxs[idx]], [1.0], Int[spec.rx_idxs[idx]],
                    exp_dests, exp_rates, exp_rxs,
                    _BranchChainPlan[],
                    Union{Int, Nothing}[], Float64[], Int[],
                    false, false,
                    "Compartment `$sp_name` has non-Erlang dwell `$d` (approximated by Erlang($(me.k))).",
                )
            elseif approximate === :markov_surrogate
                sr = surrogate_rates_competing(spec.dists)
                if any(r -> !isfinite(r) || r < 0.0, sr.rates)
                    throw(ArgumentError("Cannot build Markovian surrogate for compartment `$sp_name`: surrogate exit rate is non-finite or negative ($(sr.rates)) (e.g. zero-mean `Dirac(0.0)` dwell has infinite exit rate)."))
                end
                return _CompartmentExpansionPlan(
                    spec.species_idx, :markov_surrogate, 1, 0.0,
                    Union{Int, Nothing}[], Float64[], Int[],
                    Union{Int, Nothing}[], Float64[], Int[],
                    _BranchChainPlan[],
                    copy(spec.dest_idxs), sr.rates, copy(spec.rx_idxs),
                    false, false,
                    "Compartment `$sp_name` has non-Erlang dwell `$d` (moment-matched Markov surrogate).",
                )
            else
                return _CompartmentExpansionPlan(
                    spec.species_idx, :unchanged, 0, 0.0,
                    Union{Int, Nothing}[], Float64[], Int[],
                    Union{Int, Nothing}[], Float64[], Int[],
                    _BranchChainPlan[],
                    Union{Int, Nothing}[], Float64[], Int[],
                    false, false,
                    "Compartment `$sp_name` has non-Erlang dwell `$d`.",
                )
            end
        else
            # Multiple non-exponential competing exits: cannot be exactly Erlang-expanded
            if approximate === :markov_surrogate || approximate === :erlang
                sr = surrogate_rates_competing(spec.dists)
                if any(r -> !isfinite(r) || r < 0.0, sr.rates)
                    throw(ArgumentError("Cannot build Markovian surrogate for compartment `$sp_name`: surrogate exit rate is non-finite or negative ($(sr.rates)) (e.g. zero-mean `Dirac(0.0)` dwell has infinite exit rate)."))
                end
                return _CompartmentExpansionPlan(
                    spec.species_idx, :markov_surrogate, 1, 0.0,
                    Union{Int, Nothing}[], Float64[], Int[],
                    Union{Int, Nothing}[], Float64[], Int[],
                    _BranchChainPlan[],
                    copy(spec.dest_idxs), sr.rates, copy(spec.rx_idxs),
                    false, false,
                    "Compartment `$sp_name` has multiple non-exponential competing risks (Markov surrogate).",
                )
            else
                return _CompartmentExpansionPlan(
                    spec.species_idx, :unchanged, 0, 0.0,
                    Union{Int, Nothing}[], Float64[], Int[],
                    Union{Int, Nothing}[], Float64[], Int[],
                    _BranchChainPlan[],
                    Union{Int, Nothing}[], Float64[], Int[],
                    false, false,
                    "Compartment `$sp_name` has $(length(nonexp_idxs)) competing non-exponential clocks.",
                )
            end
        end
    elseif spec.policy === :branching || spec.policy === :composite
        # External exits (for :composite) must be Exponential for exact Erlang expansion
        exp_dests = Union{Int, Nothing}[]
        exp_rates = Float64[]
        exp_rxs = Int[]
        ext_all_exp = true
        if spec.policy === :composite
            for i in eachindex(spec.ext_dists)
                d = spec.ext_dists[i]
                if _is_finite_exp(d)
                    push!(exp_dests, spec.ext_dest_idxs[i])
                    push!(exp_rates, 1.0 / Float64(Distributions.scale(d)))
                    push!(exp_rxs, spec.ext_rx_idxs[i])
                else
                    ext_all_exp = false
                end
            end
        end

        n_br = length(spec.branch_dists)
        br_erlangs = [_is_exact_erlang(d) for d in spec.branch_dists]
        all_br_exact = ext_all_exp && all(e -> e.ok, br_erlangs)

        if approximate === :markov_surrogate && !expand_erlang
            if spec.policy === :composite
                sr_c = surrogate_rates_composite(spec.branch_probs, spec.branch_dists, spec.ext_dists)
                s_dests = vcat(copy(spec.branch_dest_idxs), copy(spec.ext_dest_idxs))
                s_rates = vcat(sr_c.branch_rates, sr_c.ext_rates)
                s_rxs = vcat(copy(spec.branch_rx_idxs), copy(spec.ext_rx_idxs))
            else
                sr = surrogate_rates_branching(spec.branch_probs, spec.branch_dists)
                s_dests = copy(spec.branch_dest_idxs)
                s_rates = copy(sr.rates)
                s_rxs = copy(spec.branch_rx_idxs)
            end
            if any(r -> !isfinite(r) || r < 0.0, s_rates)
                throw(ArgumentError("Cannot build Markovian surrogate for compartment `$sp_name`: surrogate exit rate is non-finite or negative ($s_rates) (e.g. zero-mean `Dirac(0.0)` dwell has infinite exit rate)."))
            end
            return _CompartmentExpansionPlan(
                spec.species_idx, :markov_surrogate, 1, 0.0,
                Union{Int, Nothing}[], Float64[], Int[],
                Union{Int, Nothing}[], Float64[], Int[],
                _BranchChainPlan[],
                s_dests, s_rates, s_rxs,
                false, false,
                "Compartment `$sp_name` `@branch` replaced by moment-and-routing-matched Markov surrogate.",
            )
        elseif all_br_exact
            # Check if all branches share identical (k, rate) -> single chain!
            k0 = br_erlangs[1].k
            r0 = br_erlangs[1].rate
            shared = all(e -> e.k == k0 && e.rate == r0, br_erlangs)
            if shared
                return _CompartmentExpansionPlan(
                    spec.species_idx, :single_chain, k0, r0,
                    copy(spec.branch_dest_idxs), copy(spec.branch_probs), copy(spec.branch_rx_idxs),
                    exp_dests, exp_rates, exp_rxs,
                    _BranchChainPlan[],
                    Union{Int, Nothing}[], Float64[], Int[],
                    true, true, "",
                )
            else
                branches = [
                    _BranchChainPlan(br_erlangs[b].k, br_erlangs[b].rate,
                                     spec.branch_probs[b], spec.branch_dest_idxs[b],
                                     spec.branch_rx_idxs[b])
                    for b in 1:n_br
                ]
                exact_st = (u0_count == 0)
                reason = exact_st ? "" :
                    "Compartment `$sp_name` has `@branch` with distinct branch distributions and u0[$sp_name] = $u0_count > 0 (stochastic initial branch assignment is random)."
                return _CompartmentExpansionPlan(
                    spec.species_idx, :multi_branch_chains, 0, 0.0,
                    Union{Int, Nothing}[], Float64[], Int[],
                    exp_dests, exp_rates, exp_rxs,
                    branches,
                    Union{Int, Nothing}[], Float64[], Int[],
                    exact_st, true, reason,
                )
            end
        elseif approximate === :erlang && ext_all_exp
            mes = [_moment_matched_erlang(d; max_stages = max_stages) for d in spec.branch_dists]
            k0 = mes[1].k
            r0 = mes[1].rate
            shared = all(e -> e.k == k0 && isapprox(e.rate, r0; rtol = 1e-12, atol = 0.0), mes)
            if shared
                return _CompartmentExpansionPlan(
                    spec.species_idx, :single_chain, k0, r0,
                    copy(spec.branch_dest_idxs), copy(spec.branch_probs), copy(spec.branch_rx_idxs),
                    exp_dests, exp_rates, exp_rxs,
                    _BranchChainPlan[],
                    Union{Int, Nothing}[], Float64[], Int[],
                    false, false,
                    "Compartment `$sp_name` `@branch` approximated by Erlang($k0).",
                )
            else
                branches = [
                    _BranchChainPlan(mes[b].k, mes[b].rate,
                                     spec.branch_probs[b], spec.branch_dest_idxs[b],
                                     spec.branch_rx_idxs[b])
                    for b in 1:n_br
                ]
                return _CompartmentExpansionPlan(
                    spec.species_idx, :multi_branch_chains, 0, 0.0,
                    Union{Int, Nothing}[], Float64[], Int[],
                    exp_dests, exp_rates, exp_rxs,
                    branches,
                    Union{Int, Nothing}[], Float64[], Int[],
                    false, false,
                    "Compartment `$sp_name` `@branch` approximated by parallel Erlang chains.",
                )
            end
        elseif approximate === :markov_surrogate || approximate === :erlang
            if spec.policy === :composite
                sr_c = surrogate_rates_composite(spec.branch_probs, spec.branch_dists, spec.ext_dists)
                s_dests = vcat(copy(spec.branch_dest_idxs), copy(spec.ext_dest_idxs))
                s_rates = vcat(sr_c.branch_rates, sr_c.ext_rates)
                s_rxs = vcat(copy(spec.branch_rx_idxs), copy(spec.ext_rx_idxs))
            else
                sr = surrogate_rates_branching(spec.branch_probs, spec.branch_dists)
                s_dests = copy(spec.branch_dest_idxs)
                s_rates = copy(sr.rates)
                s_rxs = copy(spec.branch_rx_idxs)
            end
            if any(r -> !isfinite(r) || r < 0.0, s_rates)
                throw(ArgumentError("Cannot build Markovian surrogate for compartment `$sp_name`: surrogate exit rate is non-finite or negative ($s_rates) (e.g. zero-mean `Dirac(0.0)` dwell has infinite exit rate)."))
            end
            return _CompartmentExpansionPlan(
                spec.species_idx, :markov_surrogate, 1, 0.0,
                Union{Int, Nothing}[], Float64[], Int[],
                Union{Int, Nothing}[], Float64[], Int[],
                _BranchChainPlan[],
                s_dests, s_rates, s_rxs,
                false, false,
                "Compartment `$sp_name` `@branch` replaced by moment-and-routing-matched Markov surrogate.",
            )
        else
            msg = !ext_all_exp ?
                "Compartment `$sp_name` has non-exponential external competing exit alongside `@branch`." :
                "Compartment `$sp_name` has non-Erlang branch distribution(s) in `@branch`."
            return _CompartmentExpansionPlan(
                spec.species_idx, :unchanged, 0, 0.0,
                Union{Int, Nothing}[], Float64[], Int[],
                Union{Int, Nothing}[], Float64[], Int[],
                _BranchChainPlan[],
                Union{Int, Nothing}[], Float64[], Int[],
                false, false, msg,
            )
        end
    end

    return _CompartmentExpansionPlan(
        spec.species_idx, :unchanged, 0, 0.0,
        Union{Int, Nothing}[], Float64[], Int[],
        Union{Int, Nothing}[], Float64[], Int[],
        _BranchChainPlan[],
        Union{Int, Nothing}[], Float64[], Int[],
        false, false, "Unsupported autonomous exit policy `:$(spec.policy)` on `$sp_name`.",
    )
end

function _has_any_heterogeneity(report::CompilationReport)::Bool
    sus_dists, inf_dists = _get_cached_het_dists(report)
    return any(!isnothing, sus_dists) || any(!isnothing, inf_dists)
end

function _has_multi_consumed_substrate(adapted::AdaptedSystem)::Bool
    for rx in adapted.reactions
        n_consumed = 0
        for (_, dn) in rx.net
            if dn < 0
                n_consumed += 1
                if dn < -1
                    return true
                end
            end
        end
        if n_consumed > 1
            return true
        end
    end
    return false
end

function _analyze_conversion_traits(prob::SellkeProblem;
                                    continuous_flow = nothing,
                                    contact::AbstractContactStructure = WellMixed())
    rep = prob.report
    sc = rep.structural
    ad = sc.adapted

    has_nonexp = _get_cached_has_nonexp(rep)
    time_dep = !ad.is_autonomous || any(rx -> rx.time_dependent, ad.reactions)
    has_het = _has_any_heterogeneity(rep)
    has_inf_k = _has_infectivity_kernels(ad)
    has_sus_k = _has_susceptibility_kernels(ad)
    eff_cf = continuous_flow !== nothing ? continuous_flow : _resolve_problem_flow(prob, nothing)
    has_cf = eff_cf !== nothing
    has_cf_jump_affect = eff_cf !== nothing && eff_cf.jump_affect! !== nothing
    has_ivs = _has_problem_interventions(prob)
    multi_sub = _has_multi_consumed_substrate(ad)

    auto_exits = _get_cached_auto_exits_vec(rep)
    plans = Dict{Int, _CompartmentExpansionPlan}()
    erlang_st = true
    erlang_fl = true
    erlang_reasons_st = String[]
    erlang_reasons_fl = String[]
    has_nonexp_init_occ = false
    has_time_dep_auto = false

    for u in sc.autonomous
        spec = auto_exits[u]
        plan = _analyze_compartment_expansion(spec, prob.u0[u], ad.species_names[u])
        plans[u] = plan
        is_mem_exp = (spec.policy === :competing && !spec.has_time_dep && all(_is_finite_exp, spec.dists))
        if spec.policy !== :absorbing && spec.policy !== :markov && !is_mem_exp
            if prob.u0[u] > 0
                has_nonexp_init_occ = true
            end
        end
        if spec.has_time_dep
            has_time_dep_auto = true
            erlang_st = false
            erlang_fl = false
            push!(erlang_reasons_st, "Compartment `$(ad.species_names[u])` has enabling-time-dependent `~ Dist(t)` dwell.")
            push!(erlang_reasons_fl, "Compartment `$(ad.species_names[u])` has enabling-time-dependent `~ Dist(t)` dwell.")
        end
        if !plan.exact_stochastic
            erlang_st = false
            !isempty(plan.reason) && push!(erlang_reasons_st, plan.reason)
        end
        if !plan.exact_fluid
            erlang_fl = false
            !isempty(plan.reason) && push!(erlang_reasons_fl, plan.reason)
        end
    end
    if !isempty(_compile_driven_thresholds(rep))
        erlang_st = false
        erlang_fl = false
        push!(erlang_reasons_st, "Generalized driven `[threshold = ...]` clocks require native `SellkeIndividual` / `SellkeHybrid`.")
        push!(erlang_reasons_fl, "Generalized driven `[threshold = ...]` clocks require native `SellkeIndividual` / `SellkeHybrid`.")
    end

    # Check if any reaction consumes an expanded/non-Markov compartment as a non-autonomous (:general_rtc) reaction
    # OR produces dn >= 2 copies simultaneously into a :multi_branch_chains / branching compartment
    expanded_sp_set = Set(u for (u, pl) in plans if pl.mode === :single_chain || pl.mode === :multi_branch_chains)
    multi_br_sp_set = Set(u for (u, pl) in plans if pl.mode === :multi_branch_chains)
    nonmarkov_sp_set = Set(u for u in sc.autonomous if begin
        sp_u = auto_exits[u]
        sp_u !== nothing && !(sp_u.policy === :absorbing || sp_u.policy === :markov ||
                              (sp_u.policy === :competing && !sp_u.has_time_dep && all(_is_finite_exp, sp_u.dists)))
    end)
    # Treat pure all-Exponential PassageSpec overrides as Markov (exact without Erlang expansion)
    has_nonexp_eff = !isempty(nonmarkov_sp_set) || !isempty(_compile_driven_thresholds(rep))

    # Non-:fresh initial condition restrictions when non-exponential compartments have u0 > 0
    ic = prob.initial_condition
    non_fresh_ic_on_nonexp = has_nonexp_eff && has_nonexp_init_occ && ic !== :fresh
    non_fresh_or_eq_ic_on_nonexp = has_nonexp_eff && has_nonexp_init_occ && (ic !== :fresh && ic !== :equilibrium)
    branch_sp_set = Set(u for u in sc.autonomous if begin
        sp_u = auto_exits[u]
        sp_u !== nothing && (sp_u.policy === :branching || sp_u.policy === :composite)
    end)
    general_consumes_expanded = false
    general_consumes_nonexp = false
    multi_prod_into_branch = false
    multi_prod_into_nonexp_branch = false
    for (r_idx, rx) in enumerate(ad.reactions)
        if sc.reaction_kinds[r_idx] === :general_rtc
            for (si, dn) in rx.net
                if dn < 0
                    (si in expanded_sp_set) && (general_consumes_expanded = true)
                    (si in nonmarkov_sp_set) && (general_consumes_nonexp = true)
                end
            end
        end
        for (si, dn) in rx.net
            if dn >= 2
                (si in multi_br_sp_set) && (multi_prod_into_branch = true)
                (si in branch_sp_set) && (multi_prod_into_nonexp_branch = true)
            end
        end
    end
    if general_consumes_expanded
        erlang_st = false
        erlang_fl = false
        push!(erlang_reasons_st, "A general multi-body reaction consumes a non-exponential compartment.")
        push!(erlang_reasons_fl, "A general multi-body reaction consumes a non-exponential compartment.")
    end
    if multi_prod_into_branch
        erlang_st = false
        erlang_fl = false
        push!(erlang_reasons_st, "A reaction produces >= 2 simultaneous copies into a multi-branch `@branch` compartment.")
        push!(erlang_reasons_fl, "A reaction produces >= 2 simultaneous copies into a multi-branch `@branch` compartment.")
    end

    return (
        has_nonexp = has_nonexp_eff,
        has_any_auto_override = has_nonexp,
        has_time_dep_auto = has_time_dep_auto,
        erlang_expandable_stochastic = has_nonexp_eff ? erlang_st : true,
        erlang_expandable_fluid = has_nonexp_eff ? erlang_fl : true,
        erlang_reasons_stochastic = erlang_reasons_st,
        erlang_reasons_fluid = erlang_reasons_fl,
        time_dependent = time_dep,
        has_heterogeneity = has_het,
        has_infectivity_kernel = has_inf_k,
        has_susceptibility_kernel = has_sus_k,
        has_continuous_flow = has_cf,
        has_cf_jump_affect = has_cf_jump_affect,
        has_interventions = has_ivs,
        contact_type = typeof(contact),
        equivalence = prob.equivalence,
        non_fresh_ic_on_nonexp = non_fresh_ic_on_nonexp,
        non_fresh_or_eq_ic_on_nonexp = non_fresh_or_eq_ic_on_nonexp,
        multi_consumed_substrate = multi_sub,
        general_consumes_expanded = general_consumes_expanded,
        general_consumes_nonexp = general_consumes_nonexp,
        multi_prod_into_branch = multi_prod_into_branch,
        multi_prod_into_nonexp_branch = multi_prod_into_nonexp_branch,
        plans = plans,
    )
end

# ---------------------------------------------------------------------------
# Public Inspection API: convertible_types
# ---------------------------------------------------------------------------

"""
    convertible_types(prob::SellkeProblem;
                      continuous_flow = nothing,
                      contact = WellMixed(),
                      include_approximate = true,
                      include_unsupported = true) -> ConversionReport

Analyze `prob` and return a `ConversionReport` listing all external SciML and
ecosystem problem types (`JumpProblem`, `DiscreteProblem`, `PDMPProblem`,
`ODEProblem`, `SDEProblem`) to which `prob` can be converted, along with:
- mathematical status (`:exact`, `:exact_erlang`, `:approximate`, `:unsupported`),
- whether the target constructor is currently loaded (`available`),
- required keyword options (e.g. `expand_erlang = true`), and
- blocking reasons or semantic caveats (such as dropping `:coupled` Philox4x64 noise).
"""
function convertible_types(prob::SellkeProblem;
                           continuous_flow = nothing,
                           contact::AbstractContactStructure = WellMixed(),
                           include_approximate::Bool = true,
                           include_unsupported::Bool = true)::ConversionReport
    eff_cf_ct = _resolve_problem_flow(prob, continuous_flow)
    tr = _analyze_conversion_traits(prob; continuous_flow = eff_cf_ct, contact = contact)
    candidates = ConversionCandidate[]

    eq_caveat = prob.equivalence === :counts ? nothing :
        "Requires `force_counts = true` (drops `:$(prob.equivalence)` Sellke noise/identity contract; reproduces `:counts` law only)."

    # --- 1. JumpProcesses.JumpProblem ---
    let
        blockers = String[]
        caveats = String[]
        tr.has_infectivity_kernel && push!(blockers, "Age-of-infection `@infectivity` kernel requires `SellkeHybrid` / `SellkeRenewal` / `SellkeDiscrete`.")
        tr.has_susceptibility_kernel && push!(blockers, "Continuous waning `@susceptibility` kernel requires `SellkeWaning()`.")
        tr.has_interventions      && push!(blockers, "Scheduled interventions / `InterventionProgram` are not lowered to `JumpProblem`; use `SellkeHybrid` or `SellkeDiscrete`.")
        tr.has_heterogeneity      && push!(blockers, "Individual susceptibility/infectivity heterogeneity cannot be represented in count-level `JumpProblem`.")
        !(contact isa WellMixed)  && push!(blockers, "Structured contact `$(nameof(tr.contact_type))` is not lowered; use `SellkeNetwork()` or `SellkeDiscrete()` (already faster than per-edge SSA).")
        tr.has_time_dep_auto      && push!(blockers, "Enabling-time-dependent autonomous dwell `~ Dist(t)` cannot be lowered to `JumpProblem`; use `SellkeHybrid` or `SellkeDiscrete`.")
        tr.non_fresh_ic_on_nonexp && push!(blockers, "Non-`:fresh` initial condition `$(prob.initial_condition)` on non-exponential compartment(s) cannot be represented with fixed integer `u0`.")
        (tr.has_cf_jump_affect && tr.has_nonexp) && push!(blockers, "`ContinuousFlow` with `jump_affect!` cannot be lowered alongside non-exponential stage expansion (expanded state/reaction indices differ from the original model); use `SellkeHybrid`.")
        if tr.has_nonexp && !tr.erlang_expandable_stochastic && !tr.has_time_dep_auto
            append!(blockers, tr.erlang_reasons_stochastic)
            push!(blockers, "For an approximate conversion, pass `approximate = :markov_surrogate` or `approximate = :erlang`.")
        end

        status, req_opt, notes = if !isempty(blockers)
            (:unsupported, nothing, "Exact SSA / VariableRateJump simulation via JumpProcesses.jl.")
        elseif !tr.has_nonexp
            n = if tr.has_continuous_flow
                "Exact coupled ODE + VariableRateJump PDMP via JumpProcesses.jl."
            elseif tr.time_dependent
                "Exact time-varying VariableRateJump via JumpProcesses.jl."
            else
                "Exact CTMC SSA (`Direct`, `SortingDirect`, `RSSA`, `NRM`); typically 2x-4x faster than Sellke for well-mixed Markov full trajectories."
            end
            (:exact, nothing, n)
        else
            (:exact_erlang, "expand_erlang = true",
             "Exact Erlang linear-chain CTMC expansion via JumpProcesses.jl (fastest for small integer shape k <= 8).")
        end
        if status !== :unsupported && eq_caveat !== nothing
            push!(caveats, eq_caveat)
        end
        cand = ConversionCandidate(
            :JumpProblem, _JUMP_TYPE_REF[], status, _JUMP_BACKEND[] !== nothing,
            "JumpProcesses", req_opt, notes,
            status === :unsupported ? blockers : caveats,
        )
        if status !== :unsupported || include_unsupported
            push!(candidates, cand)
        end
    end

    # --- 2. SciMLBase.DiscreteProblem (O(1)-in-N chain-binomial) ---
    let
        blockers = String[]
        caveats = String[]
        tr.has_infectivity_kernel   && push!(blockers, "Age-of-infection `@infectivity` kernel requires `SellkeDiscrete` / `SellkeRenewal`.")
        tr.has_susceptibility_kernel && push!(blockers, "Continuous waning `@susceptibility` kernel requires `SellkeWaning()`.")
        tr.has_interventions        && push!(blockers, "Scheduled interventions / `InterventionProgram` are not lowered to `DiscreteProblem`; use `SellkeDiscrete` or `SellkeHybrid`.")
        tr.has_heterogeneity        && push!(blockers, "Individual susceptibility/infectivity heterogeneity cannot be represented in aggregate binomial counts.")
        !(contact isa WellMixed)    && push!(blockers, "Structured contact `$(nameof(tr.contact_type))` requires `SellkeDiscrete(; contact = ...)` or `SellkeNetwork()`.")
        tr.has_continuous_flow      && push!(blockers, "`ContinuousFlow` is not supported in discrete-time `DiscreteProblem`; use `SellkeHybrid` or `JumpProblem` / `PDMPProblem`.")
        tr.multi_consumed_substrate && push!(blockers, "Multi-substrate reactions consuming >1 distinct compartment cannot be factored into per-compartment binomial draws.")
        tr.has_time_dep_auto        && push!(blockers, "Enabling-time-dependent autonomous dwell `~ Dist(t)` cannot be lowered to `DiscreteProblem`; use `SellkeDiscrete` or `SellkeHybrid`.")
        tr.non_fresh_ic_on_nonexp   && push!(blockers, "Non-`:fresh` initial condition `$(prob.initial_condition)` on non-exponential compartment(s) cannot be represented in aggregate counts.")
        if tr.has_nonexp && !tr.erlang_expandable_stochastic && !tr.has_time_dep_auto
            append!(blockers, tr.erlang_reasons_stochastic)
            push!(blockers, "For an approximate conversion, pass `approximate = :markov_surrogate` or `approximate = :erlang`.")
        end

        status, req_opt, notes = if !isempty(blockers)
            (:unsupported, nothing, "O(1)-in-N vectorized chain-binomial / multinomial discrete-time simulator.")
        elseif !tr.has_nonexp
            (:exact, nothing,
             "Exact O(1)-in-N chain-binomial matching `SellkeDiscrete(; dt, hazard_mode)` (and discrete-time approx of continuous CTMC); solve with `SellkeChainBinomial()` or `FunctionMap()`.")
        else
            push!(caveats, "Erlang-expanded `DiscreteProblem` discretizes each linear-chain stage at step `dt`, producing an `O(dt)` negative-binomial dwell approximation rather than quantized continuous `Gamma(k, θ)`.")
            (:approximate, "expand_erlang = true",
             "Erlang-expanded O(1)-in-N chain-binomial (`O(dt)` multi-stage discretization approximation of `Gamma(k, θ)`); solve with `SellkeChainBinomial()` or `FunctionMap()`.")
        end
        if status !== :unsupported && eq_caveat !== nothing
            push!(caveats, eq_caveat)
        end
        cand = ConversionCandidate(
            :DiscreteProblem, SciMLBase.DiscreteProblem, status, true,
            nothing, req_opt, notes,
            status === :unsupported ? blockers : caveats,
        )
        if (status === :exact || status === :exact_erlang) ||
           (status === :approximate && include_approximate) ||
           (status === :unsupported && include_unsupported)
            push!(candidates, cand)
        end
    end

    # --- 3. PiecewiseDeterministicMarkovProcesses.PDMPProblem ---
    let
        blockers = String[]
        caveats = String[]
        tr.has_infectivity_kernel && push!(blockers, "Age-of-infection `@infectivity` kernel cannot be represented in `PDMPProblem`.")
        tr.has_susceptibility_kernel && push!(blockers, "Continuous waning `@susceptibility` kernel cannot be represented in `PDMPProblem`.")
        tr.has_interventions      && push!(blockers, "Scheduled interventions / `InterventionProgram` are not lowered to `PDMPProblem`; use `SellkeHybrid`.")
        tr.has_heterogeneity      && push!(blockers, "Individual susceptibility/infectivity heterogeneity cannot be represented in `PDMPProblem`.")
        !(contact isa WellMixed)  && push!(blockers, "Structured contact `$(nameof(tr.contact_type))` is not lowered to `PDMPProblem`.")
        tr.has_time_dep_auto      && push!(blockers, "Enabling-time-dependent autonomous dwell `~ Dist(t)` cannot be lowered to `PDMPProblem`; use `SellkeHybrid`.")
        tr.non_fresh_ic_on_nonexp && push!(blockers, "Non-`:fresh` initial condition `$(prob.initial_condition)` on non-exponential compartment(s) cannot be represented in `PDMPProblem`.")
        (tr.has_cf_jump_affect && tr.has_nonexp) && push!(blockers, "`ContinuousFlow` with `jump_affect!` cannot be lowered alongside non-exponential stage expansion (expanded state/reaction indices differ from the original model); use `SellkeHybrid`.")
        if tr.has_nonexp && !tr.erlang_expandable_stochastic && !tr.has_time_dep_auto
            append!(blockers, tr.erlang_reasons_stochastic)
            push!(blockers, "For an approximate conversion, pass `approximate = :markov_surrogate` or `approximate = :erlang`.")
        end

        status, req_opt, notes = if !isempty(blockers)
            (:unsupported, nothing, "Piecewise-deterministic Markov process (CHV / Rejection) via PiecewiseDeterministicMarkovProcesses.jl.")
        elseif !tr.has_nonexp
            (:exact, nothing,
             "Exact PDMP via `to_pdmp_problem(prob; continuous_flow=..., phantom_rate=...)` (pass `phantom_rate > 0` if extinction I = 0 is reachable).")
        else
            (:exact_erlang, "expand_erlang = true",
             "Exact Erlang-expanded PDMP via `to_pdmp_problem(prob; expand_erlang = true, ...)`")
        end
        if status !== :unsupported && eq_caveat !== nothing
            push!(caveats, eq_caveat)
        end
        cand = ConversionCandidate(
            :PDMPProblem, _PDMP_TYPE_REF[], status, _PDMP_BACKEND[] !== nothing,
            "PiecewiseDeterministicMarkovProcesses", req_opt, notes,
            status === :unsupported ? blockers : caveats,
        )
        if status !== :unsupported || include_unsupported
            push!(candidates, cand)
        end
    end

    # --- 4. SciMLBase.ODEProblem (mean-field fluid limit) ---
    let
        blockers = String[]
        caveats = String[]
        tr.has_infectivity_kernel       && push!(blockers, "Age-of-infection `@infectivity` kernel cannot be lowered to a finite-dimensional ODE.")
        tr.has_susceptibility_kernel    && push!(blockers, "Continuous waning `@susceptibility` kernel cannot be lowered to a finite-dimensional ODE; use `waning_flln`.")
        tr.has_interventions            && push!(blockers, "Scheduled interventions / `InterventionProgram` are not lowered to `ODEProblem`; use `SellkeHybrid` or attach callbacks manually.")
        tr.has_cf_jump_affect           && push!(blockers, "`ContinuousFlow` with discrete `jump_affect!` callbacks cannot be lowered to a continuous `ODEProblem`; use `SellkeHybrid`, `JumpProblem`, or `PDMPProblem`.")
        !(contact isa WellMixed)        && push!(blockers, "Structured contact `$(nameof(tr.contact_type))` cannot be lowered to a well-mixed ODE.")
        tr.has_heterogeneity            && push!(blockers, "Individual heterogeneity requires `allow_heterogeneity = true` (replaces multipliers by mean values).")
        tr.has_time_dep_auto            && push!(blockers, "Enabling-time-dependent autonomous dwell `~ Dist(t)` cannot be lowered to `ODEProblem`; use `SellkeHybrid` or `SellkeDiscrete`.")
        tr.non_fresh_or_eq_ic_on_nonexp && push!(blockers, "Initial condition `$(prob.initial_condition)` on non-exponential compartment(s) cannot be lowered to an Erlang ODE (only `:fresh` and `:equilibrium` are supported).")

        status, req_opt, notes = if !isempty(blockers)
            (:unsupported, nothing, "Deterministic mean-field (Kurtz fluid-limit) ODEProblem.")
        elseif !tr.has_nonexp
            n = tr.has_continuous_flow ?
                "Deterministic mean-field ODE coupled with `ContinuousFlow` (O(1) in N)." :
                "Deterministic mean-field (Kurtz fluid-limit) ODEProblem (O(1) in N)."
            (:approximate, nothing, n)
        elseif tr.erlang_expandable_fluid
            (:approximate, "expand_erlang = true",
             "Exact Erlang-chain mean-field ODE limit (expands integer Gamma/Erlang dwells; O(1) in N).")
        else
            (:approximate, "approximate = :markov_surrogate (or :erlang)",
             "Mean-field ODE limit using moment-and-routing-matched Markovian or Erlang surrogate.")
        end
        if status !== :unsupported
            push!(caveats, "Deterministic large-N approximation (drops demographic stochasticity and extinction probability).")
        end
        cand = ConversionCandidate(
            :ODEProblem, SciMLBase.ODEProblem, status, true,
            nothing, req_opt, notes,
            status === :unsupported ? blockers : caveats,
        )
        if (status === :approximate && include_approximate) ||
           (status === :unsupported && include_unsupported)
            push!(candidates, cand)
        end
    end

    # --- 5. SciMLBase.SDEProblem (chemical Langevin diffusion limit) ---
    let
        blockers = String[]
        caveats = String[]
        tr.has_infectivity_kernel       && push!(blockers, "Age-of-infection `@infectivity` kernel cannot be lowered to a finite-dimensional SDE.")
        tr.has_susceptibility_kernel    && push!(blockers, "Continuous waning `@susceptibility` kernel cannot be lowered to a finite-dimensional SDE.")
        tr.has_interventions            && push!(blockers, "Scheduled interventions / `InterventionProgram` are not lowered to `SDEProblem`; use `SellkeHybrid`.")
        !(contact isa WellMixed)        && push!(blockers, "Structured contact `$(nameof(tr.contact_type))` cannot be lowered to a well-mixed SDE.")
        tr.has_continuous_flow          && push!(blockers, "`ContinuousFlow` is not supported in `SDEProblem`; use `ODEProblem`, `JumpProblem`, or `PDMPProblem`.")
        tr.has_heterogeneity            && push!(blockers, "Individual heterogeneity requires `allow_heterogeneity = true` (replaces multipliers by mean values).")
        tr.has_time_dep_auto            && push!(blockers, "Enabling-time-dependent autonomous dwell `~ Dist(t)` cannot be lowered to `SDEProblem`; use `SellkeHybrid` or `SellkeDiscrete`.")
        tr.non_fresh_or_eq_ic_on_nonexp && push!(blockers, "Initial condition `$(prob.initial_condition)` on non-exponential compartment(s) cannot be lowered to an Erlang SDE (only `:fresh` and `:equilibrium` are supported).")

        status, req_opt, notes = if !isempty(blockers)
            (:unsupported, nothing, "Chemical Langevin diffusion SDEProblem.")
        elseif !tr.has_nonexp
            (:approximate, nothing, "Chemical Langevin SDEProblem (continuous-state diffusion approximation; O(1) in N).")
        elseif tr.erlang_expandable_fluid
            (:approximate, "expand_erlang = true",
             "Erlang-expanded chemical Langevin SDEProblem (O(1) in N).")
        else
            (:approximate, "approximate = :markov_surrogate (or :erlang)",
             "Chemical Langevin SDEProblem using moment-and-routing-matched Markovian or Erlang surrogate.")
        end
        if status !== :unsupported
            push!(caveats, "Continuous-state diffusion approximation (may hit zero boundary at small counts; drops discrete extinction exactness).")
        end
        cand = ConversionCandidate(
            :SDEProblem, SciMLBase.SDEProblem, status, true,
            nothing, req_opt, notes,
            status === :unsupported ? blockers : caveats,
        )
        if (status === :approximate && include_approximate) ||
           (status === :unsupported && include_unsupported)
            push!(candidates, cand)
        end
    end

    return ConversionReport(prob, candidates, tr)
end

# ---------------------------------------------------------------------------
# Shared Erlang Linear-Chain & Surrogate ReactionSystem Lowering
# ---------------------------------------------------------------------------

function _make_fresh_species(base::Symbol, used::Set{Symbol}, t_iv)
    nm = base
    idx = 1
    while nm in used
        nm = Symbol(base, :_, idx)
        idx += 1
    end
    push!(used, nm)
    sp = Catalyst.tospecies(Symbolics.variable(nm; T = Symbolics.FnType{Tuple, Real, Nothing})(t_iv))
    return nm, sp
end

function _validate_conversion_common(prob::SellkeProblem, tr, target_name::String;
                                     exact_target::Bool,
                                     expand_erlang::Bool,
                                     approximate::Symbol,
                                     force_counts::Bool,
                                     allow_heterogeneity::Bool = false,
                                     allow_continuous_flow::Bool = false,
                                     require_single_substrate::Bool = false)
    (approximate === :none || approximate === :markov_surrogate || approximate === :erlang) ||
        throw(ArgumentError("`approximate` must be `:none`, `:markov_surrogate`, or `:erlang`; got `:$approximate`."))

    tr.has_infectivity_kernel &&
        throw(ArgumentError("Cannot convert to `$target_name`: model uses age-of-infection `@infectivity` kernel (requires `SellkeHybrid`, `SellkeRenewal`, or `SellkeDiscrete`)."))

    tr.has_susceptibility_kernel &&
        throw(ArgumentError("Cannot convert to `$target_name`: model uses continuous waning `@susceptibility` kernel (requires `SellkeWaning()` or `waning_flln`)."))

    tr.has_interventions &&
        throw(ArgumentError("Cannot convert to `$target_name`: `SellkeProblem` carries scheduled interventions / `InterventionProgram` (use `SellkeHybrid` or `SellkeDiscrete`)."))

    if tr.has_heterogeneity && !allow_heterogeneity
        hint = exact_target ? "" : " Pass `allow_heterogeneity = true` to average out individual multipliers in the mean-field/diffusion limit."
        throw(ArgumentError("Cannot convert to `$target_name`: model has individual susceptibility/infectivity heterogeneity.$hint"))
    end

    if tr.has_continuous_flow && !allow_continuous_flow
        throw(ArgumentError("Cannot convert to `$target_name`: `ContinuousFlow` is not supported by this target."))
    end
    if tr.has_cf_jump_affect && tr.has_nonexp
        throw(ArgumentError("Cannot convert to `$target_name`: `ContinuousFlow` with `jump_affect!` cannot be lowered alongside non-exponential stage expansion; use `SellkeHybrid`."))
    end
    if tr.has_time_dep_auto
        throw(ArgumentError("Cannot convert to `$target_name`: enabling-time-dependent `~ Dist(t)` passage times cannot be represented by a stationary Markov or Erlang surrogate; use `SellkeHybrid` or `SellkeDiscrete`."))
    end

    if require_single_substrate && tr.multi_consumed_substrate
        throw(ArgumentError("Cannot convert to `$target_name`: reaction consumes >1 substrate simultaneously, which cannot be factored into per-compartment binomial draws."))
    end

    if exact_target && prob.equivalence !== :counts && !force_counts
        throw(ArgumentError("Cannot convert `:$(prob.equivalence)` `SellkeProblem` to `$target_name` without `force_counts = true` (external backends do not preserve `:$(prob.equivalence)` Philox4x64 coupling or individual identities)."))
    end

    if tr.has_nonexp
        if exact_target && tr.non_fresh_ic_on_nonexp
            throw(ArgumentError("Cannot convert to `$target_name`: non-`:fresh` initial condition `$(prob.initial_condition)` on non-exponential compartment(s) cannot be represented with fixed integer `u0`."))
        elseif !exact_target && tr.non_fresh_or_eq_ic_on_nonexp
            throw(ArgumentError("Cannot convert to `$target_name`: initial condition `$(prob.initial_condition)` on non-exponential compartment(s) is not supported (only `:fresh` and `:equilibrium`)."))
        end
        if !expand_erlang && approximate === :none
            can_er = exact_target ? tr.erlang_expandable_stochastic : tr.erlang_expandable_fluid
            if can_er
                throw(ArgumentError("Cannot convert non-exponential `SellkeProblem` to `$target_name` with `expand_erlang = false`. Pass `expand_erlang = true` for exact Erlang linear-chain expansion (or `approximate = :markov_surrogate`)."))
            else
                reasons_str = join(exact_target ? tr.erlang_reasons_stochastic : tr.erlang_reasons_fluid, " ")
                throw(ArgumentError("Cannot convert non-exponential `SellkeProblem` to `$target_name` exactly: $reasons_str Pass `approximate = :markov_surrogate` or `approximate = :erlang` to opt into an explicit approximation."))
            end
        elseif expand_erlang && approximate === :none
            can_er = exact_target ? tr.erlang_expandable_stochastic : tr.erlang_expandable_fluid
            if !can_er
                reasons_str = join(exact_target ? tr.erlang_reasons_stochastic : tr.erlang_reasons_fluid, " ")
                throw(ArgumentError("Exact Erlang expansion (`expand_erlang = true`) is not valid for `$target_name`: $reasons_str Pass `approximate = :markov_surrogate` or `approximate = :erlang` for an explicit approximation."))
            end
        elseif approximate === :erlang
            if tr.general_consumes_expanded || tr.general_consumes_nonexp
                throw(ArgumentError("Cannot lower `$target_name` with `approximate = :erlang`: a general multi-body reaction consumes a stage-expanded compartment. Pass `approximate = :markov_surrogate` instead."))
            end
            if tr.multi_prod_into_branch || tr.multi_prod_into_nonexp_branch
                throw(ArgumentError("Cannot lower `$target_name` with `approximate = :erlang`: a reaction produces >= 2 simultaneous copies into a multi-branch `@branch` compartment. Pass `approximate = :markov_surrogate` instead."))
            end
        end
    end
    return nothing
end

function _het_mean_scale_for_rx(ad::AdaptedSystem, sc::StructuralClassification,
                                r_idx::Int, sus_means::Vector{Float64},
                                inf_means::Vector{Float64},
                                has_inf_het::AbstractVector{Bool})
    rx = ad.reactions[r_idx]
    scale = 1.0
    src = sc.reaction_sources[r_idx]
    # Determine once whether `r_idx` is a driven infection reaction (exact parity with `individual.jl`)
    is_inf_rx = (src !== nothing && !(src in sc.autonomous)) ? _is_driven_rx_infection(sc, ad, r_idx) : false
    if is_inf_rx && sus_means[src] != 1.0
        scale *= sus_means[src]
    end
    # Apply [infectivity] donor multipliers ONLY to infection reactions and never to self-exits (`si != src`).
    # Keep catalyst-power scaling separate from `propensity_expr` (which already contains catalyst species)
    # while rewriting numerator-only donor appearances in both `rate_expr` and `propensity_expr`!
    sus_scale = scale
    cat_scale = 1.0
    subs_rate = Dict{Any, Any}()
    subs_prop = Dict{Any, Any}()
    if is_inf_rx
        cat_mult = Dict{Int, Int}()
        for (si, st) in rx.catalysts
            cat_mult[si] = get(cat_mult, si, 0) + st
        end
        rvars = Symbolics.get_variables(rx.rate_expr)
        for si in eachindex(ad.species)
            si == src && continue
            has_inf_het[si] || continue
            inf_means[si] == 1.0 && continue
            subs_prop[ad.species[si]] = inf_means[si] * ad.species[si]
            if haskey(cat_mult, si)
                cat_scale *= inf_means[si]^cat_mult[si]
            end
            if any(v -> isequal(v, ad.species[si]), rvars)
                subs_rate[ad.species[si]] = inf_means[si] * ad.species[si]
            end
        end
    end
    return (scale_rate = sus_scale * cat_scale, scale_prop = sus_scale,
            subs_rate = subs_rate, subs_prop = subs_prop)
end

"""
    _lower_to_markov_system(prob::SellkeProblem;
                            expand_erlang = false,
                            approximate = :none,
                            max_stages = 50,
                            for_fluid = false)

Lower `prob` into a pure-Markov Catalyst `ReactionSystem` (without non-exponential
Sellke metadata), expanding integer `Gamma`/`Erlang` dwells into exact linear chains
when `expand_erlang = true` or replacing general non-exponential dwells when
`approximate ∈ (:markov_surrogate, :erlang)`.
"""
function _lower_to_markov_system(prob::SellkeProblem;
                                 expand_erlang::Bool = false,
                                 approximate::Symbol = :none,
                                 max_stages::Int = 50,
                                 for_fluid::Bool = false,
                                 apply_het_means::Bool = false)
    Base.@lock _SYMBOLICS_LOCK begin
        return _lower_to_markov_system_impl(prob;
                                            expand_erlang = expand_erlang,
                                            approximate = approximate,
                                            max_stages = max_stages,
                                            for_fluid = for_fluid,
                                            apply_het_means = apply_het_means)
    end
end

function _lower_to_markov_system_impl(prob::SellkeProblem;
                                      expand_erlang::Bool = false,
                                      approximate::Symbol = :none,
                                      max_stages::Int = 50,
                                      for_fluid::Bool = false,
                                      apply_het_means::Bool = false)
    rep = prob.report
    sc = rep.structural
    ad = sc.adapted
    n_sp = length(ad.species)
    has_nonexp = _get_cached_has_nonexp(rep)
    thresh_map = _compile_driven_thresholds(rep)

    # Optionally compute finite positive mean multipliers for heterogeneity averaging
    sus_means = ones(Float64, n_sp)
    inf_means = ones(Float64, n_sp)
    has_inf_het = falses(n_sp)
    any_nonunit_het = false
    if apply_het_means
        sus_dists, inf_dists = _get_cached_het_dists(rep)
        for i in 1:n_sp
            if sus_dists[i] !== nothing
                m = _dist_mean_safe(sus_dists[i])
                (isfinite(m) && m > 0.0) ||
                    throw(ArgumentError("Cannot average `[susceptibility]` on `$(ad.species_names[i])`: requires finite positive mean (got $m)."))
                sus_means[i] = m
                m != 1.0 && (any_nonunit_het = true)
            end
            if inf_dists[i] !== nothing
                m = _dist_mean_safe(inf_dists[i])
                (isfinite(m) && m > 0.0) ||
                    throw(ArgumentError("Cannot average `[infectivity]` on `$(ad.species_names[i])`: requires finite positive mean (got $m)."))
                inf_means[i] = m
                has_inf_het[i] = true
                m != 1.0 && (any_nonunit_het = true)
            end
        end
    end

    p_pairs = Pair{Any, Float64}[p => rep.param_values[p] for p in ad.parameters]
    auto_exits = _get_cached_auto_exits_vec(rep)
    has_suppressed = any(sp -> sp !== nothing && !isempty(sp.zero_branch_rx_idxs), auto_exits)

    if !has_nonexp && isempty(thresh_map) && !any_nonunit_het && !has_suppressed
        u0_vals = for_fluid ? Float64.(prob.u0) : copy(prob.u0)
        u0_pairs = Pair{Any, eltype(u0_vals)}[ad.species[i] => u0_vals[i] for i in 1:n_sp]
        return (
            rn = prob.system,
            u0_pairs = u0_pairs,
            u0_vec = u0_vals,
            p_pairs = p_pairs,
            species = copy(ad.species),
            species_names = copy(ad.species_names),
            stage_map = Dict{Symbol, Vector{Symbol}}(),
            stage_to_orig = collect(1:n_sp),
            orig_rx_idxs = collect(1:length(ad.reactions)),
            n_orig = n_sp,
            expanded = false,
            branch_entry_stage_names = [Tuple{Symbol, Float64}[] for _ in 1:n_sp],
        )
    end

    t_iv = ad.iv
    used_names = Set{Symbol}(ad.species_names)

    # Build per-compartment expansion plan
    plans = Dict{Int, _CompartmentExpansionPlan}()
    for u in sc.autonomous
        plans[u] = _analyze_compartment_expansion(
            auto_exits[u], prob.u0[u], ad.species_names[u];
            expand_erlang = expand_erlang,
            approximate = approximate, max_stages = max_stages,
        )
    end

    # Track for every original species index `i`:
    #   - `stage_syms[i]`      : Vector{Any} of all symbolic stage species representing `i`
    #   - `stage_names[i]`     : Vector{Symbol} of stage names
    #   - `entry_branches[i]`  : Vector{Tuple{Float64, Any}} of `(prob, entry_stage_sym)`
    #   - `sum_expr[i]`        : symbolic sum of all stage species for `i`
    new_sps = Any[]
    new_sp_names = Symbol[]
    stage_to_orig = Int[]
    u0_new = for_fluid ? Float64[] : Int[]
    stage_syms = Vector{Vector{Any}}(undef, n_sp)
    stage_names = Vector{Vector{Symbol}}(undef, n_sp)
    entry_branches = Vector{Vector{Tuple{Float64, Any}}}(undef, n_sp)
    branch_entry_stage_names = [Tuple{Symbol, Float64}[] for _ in 1:n_sp]
    sum_expr = Vector{Any}(undef, n_sp)
    stage_map = Dict{Symbol, Vector{Symbol}}()

    ic = prob.initial_condition

    for i in 1:n_sp
        pl = get(plans, i, nothing)
        sname = ad.species_names[i]
        if pl === nothing || pl.mode === :unchanged || pl.mode === :markov_surrogate
            sp = ad.species[i]
            push!(new_sps, sp)
            push!(new_sp_names, sname)
            push!(stage_to_orig, i)
            push!(u0_new, for_fluid ? Float64(prob.u0[i]) : prob.u0[i])
            stage_syms[i] = Any[sp]
            stage_names[i] = Symbol[sname]
            entry_branches[i] = Tuple{Float64, Any}[(1.0, sp)]
            sum_expr[i] = sp
        elseif pl.mode === :single_chain
            k = pl.k
            if k == 1
                sp = ad.species[i]
                push!(new_sps, sp)
                push!(new_sp_names, sname)
                push!(stage_to_orig, i)
                push!(u0_new, for_fluid ? Float64(prob.u0[i]) : prob.u0[i])
                stage_syms[i] = Any[sp]
                stage_names[i] = Symbol[sname]
                entry_branches[i] = Tuple{Float64, Any}[(1.0, sp)]
                sum_expr[i] = sp
            else
                syms = Any[]
                nms = Symbol[]
                # R24-M2: Max-normalize stage & competing exponential exit rates so r_st + μ_ext never overflows
                r_st = pl.stage_rate
                m_rate = r_st
                for er_v in pl.exp_exit_rates
                    er_v > m_rate && (m_rate = er_v)
                end
                ρ = if m_rate > 0.0
                    r_n = r_st / m_rate
                    μ_n = isempty(pl.exp_exit_rates) ? 0.0 : sum(x / m_rate for x in pl.exp_exit_rates)
                    (r_n + μ_n) > 0.0 ? (r_n / (r_n + μ_n)) : 1.0
                else
                    1.0
                end
                eq_w = Float64[ρ^(j - 1) for j in 1:k]
                eq_w ./= sum(eq_w)
                for j in 1:k
                    nm, sp = _make_fresh_species(Symbol(sname, :_, j), used_names, t_iv)
                    push!(new_sps, sp)
                    push!(new_sp_names, nm)
                    push!(stage_to_orig, i)
                    push!(syms, sp)
                    push!(nms, nm)
                    if for_fluid
                        if ic === :equilibrium
                            push!(u0_new, Float64(prob.u0[i]) * eq_w[j])
                        else
                            push!(u0_new, j == 1 ? Float64(prob.u0[i]) : 0.0)
                        end
                    else
                        push!(u0_new, j == 1 ? prob.u0[i] : 0)
                    end
                end
                stage_syms[i] = syms
                stage_names[i] = nms
                entry_branches[i] = Tuple{Float64, Any}[(1.0, syms[1])]
                sum_expr[i] = sum(syms)
                stage_map[sname] = nms
            end
        elseif pl.mode === :multi_branch_chains
            syms = Any[]
            nms = Symbol[]
            ebr = Tuple{Float64, Any}[]
            # R25-M4: Compute exact stationary stage weights per branch b and stage j in log-space:
            # log w_{b, j} = log(p_b) - log(r_b + μ_ext) + (j - 1) * (log(r_b) - log(r_b + μ_ext))
            # subtracting max_log_w before exponentiating avoids overflow/underflow/inversion on
            # widely separated branch rates.
            log_μ_ext = if isempty(pl.exp_exit_rates)
                -Inf
            else
                μ_ext_tot = sum(pl.exp_exit_rates)
                if isfinite(μ_ext_tot) && μ_ext_tot > 0.0
                    log(μ_ext_tot)
                else
                    m_ext = maximum(pl.exp_exit_rates)
                    m_ext > 0.0 ? (log(m_ext) + log(sum(x / m_ext for x in pl.exp_exit_rates))) : -Inf
                end
            end
            branch_stage_logws = Vector{Vector{Float64}}(undef, length(pl.branches))
            max_log_w = -Inf
            for (b_idx, br) in enumerate(pl.branches)
                log_r = br.rate > 0.0 ? log(br.rate) : -Inf
                log_denom = if isinf(log_μ_ext)
                    log_r
                elseif isinf(log_r)
                    log_μ_ext
                else
                    hi_l = max(log_r, log_μ_ext)
                    lo_l = min(log_r, log_μ_ext)
                    hi_l + log1p(exp(lo_l - hi_l))
                end
                log_base = (br.prob > 0.0 && isfinite(log_denom)) ? (log(br.prob) - log_denom) : -Inf
                log_ρ = (isfinite(log_r) && isfinite(log_denom)) ? (log_r - log_denom) : -Inf
                lws_b = Vector{Float64}(undef, br.k)
                for j in 1:br.k
                    lw = j == 1 ? log_base : (log_base + Float64(j - 1) * log_ρ)
                    lws_b[j] = lw
                    lw > max_log_w && (max_log_w = lw)
                end
                branch_stage_logws[b_idx] = lws_b
            end
            branch_stage_ws = Vector{Vector{Float64}}(undef, length(pl.branches))
            eq_tot = 0.0
            for (b_idx, lws_b) in enumerate(branch_stage_logws)
                ws_b = Float64[(isfinite(max_log_w) && isfinite(lw)) ? exp(lw - max_log_w) : 0.0 for lw in lws_b]
                branch_stage_ws[b_idx] = ws_b
                eq_tot += sum(ws_b)
            end
            # Deterministic Hamilton (largest-remainder) integer apportionment for stochastic u0 > 0
            branch_u0_int = zeros(Int, length(pl.branches))
            if !for_fluid && prob.u0[i] > 0
                n_tot_i = prob.u0[i]
                exact_shares = Float64[n_tot_i * br.prob for br in pl.branches]
                for bi in eachindex(pl.branches)
                    branch_u0_int[bi] = floor(Int, exact_shares[bi])
                end
                rem_i = n_tot_i - sum(branch_u0_int)
                if rem_i > 0
                    order_rem = sortperm(Float64[exact_shares[bi] - branch_u0_int[bi] for bi in eachindex(pl.branches)]; rev = true)
                    for rr in 1:rem_i
                        branch_u0_int[order_rem[rr]] += 1
                    end
                end
            end
            for (b_idx, br) in enumerate(pl.branches)
                b_syms = Any[]
                ws_b = branch_stage_ws[b_idx]
                for j in 1:br.k
                    nm, sp = _make_fresh_species(Symbol(sname, :_b, b_idx, :_, j), used_names, t_iv)
                    push!(new_sps, sp)
                    push!(new_sp_names, nm)
                    push!(stage_to_orig, i)
                    push!(syms, sp)
                    push!(nms, nm)
                    push!(b_syms, sp)
                    if j == 1
                        push!(branch_entry_stage_names[i], (nm, br.prob))
                    end
                    if for_fluid
                        if ic === :equilibrium && eq_tot > 0.0
                            push!(u0_new, Float64(prob.u0[i]) * ws_b[j] / eq_tot)
                        else
                            push!(u0_new, j == 1 ? Float64(prob.u0[i]) * br.prob : 0.0)
                        end
                    else
                        push!(u0_new, j == 1 ? branch_u0_int[b_idx] : 0)
                    end
                end
                push!(ebr, (br.prob, b_syms[1]))
            end
            stage_syms[i] = syms
            stage_names[i] = nms
            entry_branches[i] = ebr
            sum_expr[i] = sum(syms)
            stage_map[sname] = nms
        end
    end

    # Map original species symbolic -> sum_expr for substitution in general rate expressions
    sp_sub_map = Dict{Any, Any}(ad.species[i] => sum_expr[i] for i in 1:n_sp if length(stage_syms[i]) > 1)

    new_rxs = Catalyst.Reaction[]
    orig_rx_idxs = Int[]

    orig_cat_rxs = Catalyst.reactions(ad.system)
    function _preserved_rx_meta(orig_r_idx::Int)
        orig_r_idx <= 0 && return Pair{Symbol, Any}[]
        om = orig_cat_rxs[orig_r_idx].metadata
        isempty(om) && return Pair{Symbol, Any}[]
        return Pair{Symbol, Any}[pr for pr in om if first(pr) === :noise_scaling]
    end

    # Helper to push a first-order move/exit reaction from `src_sp` to optional original destination `dest_idx`,
    # preserving any extra non-source products (such as declared counters `+ C` on `I --> R + C`) and
    # Catalyst `[noise_scaling]` metadata from `orig_r_idx`.
    function _push_first_order!(rate_val::Float64, src_sp, dest_idx::Union{Int, Nothing}, orig_r_idx::Int = 0)
        rate_val <= 0.0 && return nothing
        meta_r = _preserved_rx_meta(orig_r_idx)
        extra_prods = Tuple{Any, Int}[]
        if orig_r_idx > 0
            orig_rx = ad.reactions[orig_r_idx]
            for (si, dn) in orig_rx.net
                dn > 0 || continue
                rem_dn = (dest_idx !== nothing && si == dest_idx) ? (dn - 1) : dn
                if rem_dn > 0
                    push!(extra_prods, (entry_branches[si][1][2], rem_dn))
                end
            end
        end
        if dest_idx === nothing
            if isempty(extra_prods)
                push!(new_rxs, Catalyst.Reaction(rate_val, [src_sp], nothing, [1], nothing; metadata = meta_r))
            else
                ep_syms = Any[ep[1] for ep in extra_prods]
                ep_s = Int[ep[2] for ep in extra_prods]
                push!(new_rxs, Catalyst.Reaction(rate_val, [src_sp], ep_syms, [1], ep_s; metadata = meta_r))
            end
            push!(orig_rx_idxs, orig_r_idx)
        else
            for (p_b, dst_sp) in entry_branches[dest_idx]
                r_b = rate_val * p_b
                r_b <= 0.0 && continue
                if isempty(extra_prods)
                    push!(new_rxs, Catalyst.Reaction(r_b, [src_sp], [dst_sp], [1], [1]; metadata = meta_r))
                else
                    p_syms = Any[dst_sp]
                    p_stoich = Int[1]
                    for (esym, edn) in extra_prods
                        pos = findfirst(s -> isequal(s, esym), p_syms)
                        if pos === nothing
                            push!(p_syms, esym)
                            push!(p_stoich, edn)
                        else
                            p_stoich[pos] += edn
                        end
                    end
                    push!(new_rxs, Catalyst.Reaction(r_b, [src_sp], p_syms, [1], p_stoich; metadata = meta_r))
                end
                push!(orig_rx_idxs, orig_r_idx)
            end
        end
        return nothing
    end

    # Track which original reaction indices are replaced by autonomous chain/surrogate reactions
    # (and suppress any zero-weight @branch reactions even when the remaining compartment is :unchanged)
    replaced_rx_idxs = Set{Int}()
    for spec in auto_exits
        spec === nothing && continue
        for r in spec.zero_branch_rx_idxs
            push!(replaced_rx_idxs, r)
        end
    end
    for (u, pl) in plans
        if pl.mode !== :unchanged
            spec = auto_exits[u]
            for r in spec.rx_idxs; push!(replaced_rx_idxs, r); end
            for r in spec.branch_rx_idxs; push!(replaced_rx_idxs, r); end
            for r in spec.ext_rx_idxs; push!(replaced_rx_idxs, r); end
        end
    end

    # 1. Emit rewritten original reactions that are NOT replaced by autonomous expansions
    for (r_idx, rx) in enumerate(ad.reactions)
        r_idx in replaced_rx_idxs && continue
        meta_orig = _preserved_rx_meta(r_idx)

        # Under approximate lowering, scale non-Exp(1) driven threshold reactions by 1 / E[M]
        base_rate_expr = rx.rate_expr
        base_prop_expr = for_fluid ?
            Catalyst.oderatelaw(orig_cat_rxs[r_idx]; combinatoric_ratelaw = ad.combinatoric_ratelaws) :
            rx.propensity_expr
        if haskey(thresh_map, r_idx)
            td = thresh_map[r_idx]
            m_td = _dist_mean_safe(td)
            (isfinite(m_td) && m_td > 0.0) ||
                throw(ArgumentError("Cannot lower driven threshold `$td` on reaction `$(rx.id)`: requires finite positive mean (got $m_td)."))
            inv_m = inv(m_td)
            (isfinite(inv_m) && inv_m > 0.0) ||
                throw(ArgumentError("Cannot lower driven threshold `$td` on reaction `$(rx.id)`: inverse mean `1 / $m_td` overflows Float64."))
            base_rate_expr = inv_m * base_rate_expr
            base_prop_expr = inv_m * base_prop_expr
        end
        if any_nonunit_het
            hs = _het_mean_scale_for_rx(ad, sc, r_idx, sus_means, inf_means, has_inf_het)
            if !isempty(hs.subs_rate)
                base_rate_expr = _rewrite_het_numerator_only(base_rate_expr, hs.subs_rate)
            end
            if !isempty(hs.subs_prop)
                base_prop_expr = _rewrite_het_numerator_only(base_prop_expr, hs.subs_prop)
            end
            if hs.scale_rate != 1.0
                base_rate_expr = hs.scale_rate * base_rate_expr
            end
            if hs.scale_prop != 1.0
                base_prop_expr = hs.scale_prop * base_prop_expr
            end
        end

        # Identify which substrates are catalysts (net >= 0) vs consumed (net < 0)
        net_dict = Dict{Int, Int}(rx.net)
        prod_dict = Dict{Int, Int}(rx.products)
        sub_dict = Dict{Int, Int}(rx.substrates)

        # Check if any expanded species appears in rate_expr directly (not just via mass-action substrates)
        rate_vars = Symbolics.get_variables(rx.rate_expr)
        expanded_in_rate = any(i -> length(stage_syms[i]) > 1 && any(v -> isequal(v, ad.species[i]), rate_vars), 1:n_sp)

        # Expanded substrates with stoichiometry 1 that can be split into pure mass-action reactions
        expanded_subs = [si for (si, _) in rx.substrates if length(stage_syms[si]) > 1]
        can_split_massaction = rx.is_massaction && !rx.only_use_rate && !expanded_in_rate &&
                               all(si -> sub_dict[si] == 1, expanded_subs) &&
                               (isempty(expanded_subs) || prod(length(stage_syms[si]) for si in expanded_subs) <= 64)

        # Products whose entry has multiple branches (or expanded single entry)
        net_pos_species = [(si, dn) for (si, dn) in rx.net if dn > 0]
        # Reject dn >= 2 simultaneous production into multi-branch compartments (cannot split independently)
        for (si, dn) in net_pos_species
            if length(entry_branches[si]) > 1 && dn > 1
                throw(ArgumentError("Cannot lower reaction `$(rx.id)` producing $dn simultaneous units into multi-branch `@branch` compartment `$(ad.species_names[si])`; use `SellkeIndividual()` or `approximate = :markov_surrogate`."))
            end
        end
        multi_br_prods = [si for (si, dn) in net_pos_species if length(entry_branches[si]) > 1 && dn == 1]

        if can_split_massaction && all(si -> length(entry_branches[si]) == 1 || (si in multi_br_prods), [si for (si, _) in net_pos_species])
            # Cartesian expansion over expanded catalyst/substrate stages
            sub_choices = isempty(expanded_subs) ? [Tuple{}()] :
                collect(Iterators.product((stage_syms[si] for si in expanded_subs)...))
            br_choices = isempty(multi_br_prods) ? [Tuple{}()] :
                collect(Iterators.product((entry_branches[si] for si in multi_br_prods)...))

            for sc_tup in sub_choices
                sub_stage_map = Dict{Int, Any}()
                for (k, si) in enumerate(expanded_subs)
                    sub_stage_map[si] = sc_tup[k]
                end
                for bc_tup in br_choices
                    br_prob = 1.0
                    prod_entry_map = Dict{Int, Any}()
                    for (k, si) in enumerate(multi_br_prods)
                        p_b, dst_sp = bc_tup[k]
                        br_prob *= p_b
                        prod_entry_map[si] = dst_sp
                    end
                    br_prob <= 0.0 && continue

                    # Build substrates list
                    r_subs = Any[]
                    r_sub_s = Int[]
                    for (si, st) in rx.substrates
                        sp_use = haskey(sub_stage_map, si) ? sub_stage_map[si] : ad.species[si]
                        push!(r_subs, sp_use)
                        push!(r_sub_s, st)
                    end

                    # Build products list: preserve catalyst stages + add net positive entries
                    prod_accum = Dict{Any, Int}()
                    prod_order = Any[]
                    function _add_prod!(sp_obj, cnt::Int)
                        cnt <= 0 && return
                        if !haskey(prod_accum, sp_obj)
                            push!(prod_order, sp_obj)
                            prod_accum[sp_obj] = cnt
                        else
                            prod_accum[sp_obj] += cnt
                        end
                    end
                    # Retained substrates (catalyst portion: min(sub_s, prod_s))
                    for (si, st) in rx.substrates
                        pst = get(prod_dict, si, 0)
                        retained = min(st, pst)
                        if retained > 0
                            sp_use = haskey(sub_stage_map, si) ? sub_stage_map[si] : ad.species[si]
                            _add_prod!(sp_use, retained)
                        end
                    end
                    # Newly produced units (net > 0) enter stage 1 (or chosen branch entry)
                    for (si, dn) in net_pos_species
                        dst_sp = if haskey(prod_entry_map, si)
                            prod_entry_map[si]
                        else
                            entry_branches[si][1][2]
                        end
                        _add_prod!(dst_sp, dn)
                    end

                    r_prods = isempty(prod_order) ? nothing : prod_order
                    r_prod_s = isempty(prod_order) ? nothing : [prod_accum[sp] for sp in prod_order]
                    r_subs_arg = isempty(r_subs) ? nothing : r_subs
                    r_sub_s_arg = isempty(r_subs) ? nothing : r_sub_s
                    r_rate = br_prob == 1.0 ? base_rate_expr : br_prob * base_rate_expr
                    push!(new_rxs, Catalyst.Reaction(r_rate, r_subs_arg, r_prods, r_sub_s_arg, r_prod_s; metadata = meta_orig))
                    push!(orig_rx_idxs, r_idx)
                end
            end
        else
            # General rate expression: substitute expanded species -> sum of stages, use only_use_rate = true
            prop_sub = isempty(sp_sub_map) ? base_prop_expr : Symbolics.substitute(base_prop_expr, sp_sub_map)
            br_choices = isempty(multi_br_prods) ? [Tuple{}()] :
                collect(Iterators.product((entry_branches[si] for si in multi_br_prods)...))
            for bc_tup in br_choices
                br_prob = 1.0
                prod_entry_map = Dict{Int, Any}()
                for (k, si) in enumerate(multi_br_prods)
                    p_b, dst_sp = bc_tup[k]
                    br_prob *= p_b
                    prod_entry_map[si] = dst_sp
                end
                br_prob <= 0.0 && continue

                r_subs = Any[]
                r_sub_s = Int[]
                prod_accum_g = Dict{Any, Int}()
                prod_order_g = Any[]
                function _add_prod_g!(sp_obj, cnt::Int)
                    cnt <= 0 && return
                    if !haskey(prod_accum_g, sp_obj)
                        push!(prod_order_g, sp_obj)
                        prod_accum_g[sp_obj] = cnt
                    else
                        prod_accum_g[sp_obj] += cnt
                    end
                end
                r_rate = br_prob == 1.0 ? prop_sub : br_prob * prop_sub
                for (si, st) in rx.substrates
                    st > 0 || continue
                    dn = get(net_dict, si, 0)
                    if dn < 0 && length(stage_syms[si]) > 1
                        throw(ArgumentError("Cannot lower reaction `$(rx.id)` consuming Erlang-expanded compartment `$(ad.species_names[si])`; use `approximate = :markov_surrogate` instead."))
                    end
                    if length(stage_syms[si]) == 1
                        push!(r_subs, ad.species[si])
                        push!(r_sub_s, st)
                        retained = min(st, get(prod_dict, si, 0))
                        retained > 0 && _add_prod_g!(ad.species[si], retained)
                    elseif !for_fluid && (rx.only_use_rate || !ad.combinatoric_ratelaws)
                        r_rate = ifelse(Symbolics.wrap(sum_expr[si]) >= st, Symbolics.wrap(r_rate), 0.0)
                    end
                end
                for (si, dn) in rx.net
                    if dn > 0
                        if dn >= 2 && length(entry_branches[si]) > 1
                            throw(ArgumentError("Cannot lower reaction `$(rx.id)` producing $dn simultaneous copies into multi-branch compartment `$(ad.species_names[si])`; use `approximate = :markov_surrogate` instead."))
                        end
                        dst_sp = haskey(prod_entry_map, si) ? prod_entry_map[si] : entry_branches[si][1][2]
                        _add_prod_g!(dst_sp, dn)
                    end
                end
                r_prods = isempty(prod_order_g) ? nothing : prod_order_g
                r_prod_s = isempty(prod_order_g) ? nothing : [prod_accum_g[sp] for sp in prod_order_g]
                push!(new_rxs, Catalyst.Reaction(
                    r_rate,
                    isempty(r_subs) ? nothing : r_subs,
                    r_prods,
                    isempty(r_subs) ? nothing : r_sub_s,
                    r_prod_s;
                    only_use_rate = true,
                    metadata = meta_orig,
                ))
                push!(orig_rx_idxs, r_idx)
            end
        end
    end

    # 2. Emit autonomous Erlang chain / Markov surrogate reactions
    for u in sc.autonomous
        pl = plans[u]
        if pl.mode === :unchanged
            continue
        elseif pl.mode === :markov_surrogate
            src_sp = ad.species[u]
            for j in eachindex(pl.surrogate_dests)
                _push_first_order!(pl.surrogate_rates[j], src_sp, pl.surrogate_dests[j], pl.surrogate_rx_idxs[j])
            end
        elseif pl.mode === :single_chain
            syms = stage_syms[u]
            k = pl.k
            meta_stage = length(pl.terminal_rx_idxs) == 1 ? _preserved_rx_meta(pl.terminal_rx_idxs[1]) : Pair{Symbol, Any}[]
            # Stage-to-stage progression
            for j in 1:(k - 1)
                push!(new_rxs, Catalyst.Reaction(pl.stage_rate, [syms[j]], [syms[j + 1]], [1], [1]; metadata = meta_stage))
                push!(orig_rx_idxs, 0)
            end
            # Terminal stage exits
            for b in eachindex(pl.terminal_dests)
                _push_first_order!(pl.stage_rate * pl.terminal_probs[b], syms[k], pl.terminal_dests[b], pl.terminal_rx_idxs[b])
            end
            # Independent exponential competing exits from EVERY stage
            for j in 1:k
                for e in eachindex(pl.exp_exit_dests)
                    _push_first_order!(pl.exp_exit_rates[e], syms[j], pl.exp_exit_dests[e], pl.exp_exit_rx_idxs[e])
                end
            end
        elseif pl.mode === :multi_branch_chains
            syms = stage_syms[u]
            offset = 0
            for br in pl.branches
                b_syms = syms[(offset + 1):(offset + br.k)]
                offset += br.k
                meta_br = _preserved_rx_meta(br.rx_idx)
                for j in 1:(br.k - 1)
                    push!(new_rxs, Catalyst.Reaction(br.rate, [b_syms[j]], [b_syms[j + 1]], [1], [1]; metadata = meta_br))
                    push!(orig_rx_idxs, 0)
                end
                _push_first_order!(br.rate, b_syms[br.k], br.dest, br.rx_idx)
                for j in 1:br.k
                    for e in eachindex(pl.exp_exit_dests)
                        _push_first_order!(pl.exp_exit_rates[e], b_syms[j], pl.exp_exit_dests[e], pl.exp_exit_rx_idxs[e])
                    end
                end
            end
        end
    end

    orig_obs = try
        ModelingToolkitBase.observed(ad.system)
    catch
        Any[]
    end
    new_obs = Symbolics.Equation[]
    for eq in orig_obs
        rhs_sub = isempty(sp_sub_map) ? eq.rhs : Symbolics.substitute(eq.rhs, sp_sub_map)
        push!(new_obs, eq.lhs ~ rhs_sub)
    end
    for i in 1:n_sp
        if length(stage_syms[i]) > 1
            push!(new_obs, ad.species[i] ~ sum_expr[i])
        end
    end
    rn_raw = if isempty(new_obs)
        Catalyst.ReactionSystem(new_rxs, t_iv, new_sps, ad.parameters;
                                name = :sellke_lowered,
                                combinatoric_ratelaws = ad.combinatoric_ratelaws)
    else
        Catalyst.ReactionSystem(new_rxs, t_iv, new_sps, ad.parameters;
                                name = :sellke_lowered,
                                observed = new_obs,
                                combinatoric_ratelaws = ad.combinatoric_ratelaws)
    end
    rn_low = Catalyst.complete(rn_raw)
    u0_pairs = Pair{Any, eltype(u0_new)}[new_sps[i] => u0_new[i] for i in eachindex(new_sps)]

    return (
        rn = rn_low,
        u0_pairs = u0_pairs,
        u0_vec = u0_new,
        p_pairs = p_pairs,
        species = new_sps,
        species_names = new_sp_names,
        stage_map = stage_map,
        stage_to_orig = stage_to_orig,
        orig_rx_idxs = orig_rx_idxs,
        n_orig = n_sp,
        expanded = true,
        branch_entry_stage_names = branch_entry_stage_names,
    )
end

@inline function _project_expanded_state!(xd_orig::AbstractVector, xd_exp::AbstractVector,
                                          stage_to_orig::Vector{Int})
    fill!(xd_orig, zero(eltype(xd_orig)))
    @inbounds for i in eachindex(stage_to_orig)
        xd_orig[stage_to_orig[i]] += xd_exp[i]
    end
    return xd_orig
end

function _compile_ode_ratelaws(adapted::AdaptedSystem, pmap)
    pdict = pmap isa Dict{Any, Float64} ? pmap : resolve_parameters(adapted, pmap)
    p_vec = Float64[pdict[p] for p in adapted.parameters]
    rxs = Catalyst.reactions(adapted.system)
    comb = adapted.combinatoric_ratelaws
    rgf!, has_params = Base.@lock _SYMBOLICS_LOCK begin
        ode_exprs = Any[Catalyst.oderatelaw(rx; combinatoric_ratelaw = comb) for rx in rxs]
        if isempty(adapted.parameters)
            _, eval! = Symbolics.build_function(ode_exprs, adapted.species, adapted.iv;
                                                expression = Val(false))
            (eval!, false)
        else
            _, eval! = Symbolics.build_function(ode_exprs, adapted.species, adapted.parameters,
                                                adapted.iv; expression = Val(false))
            (eval!, true)
        end
    end
    return _ParamBoundPropEval(rgf!, p_vec, has_params)
end

# ---------------------------------------------------------------------------
# Core Converters: ODEProblem & SDEProblem (zero extra dependencies)
# ---------------------------------------------------------------------------

"""
    SciMLBase.ODEProblem(prob::SellkeProblem;
                         expand_erlang = false,
                         approximate = :none,
                         max_stages = 50,
                         continuous_flow = nothing,
                         allow_heterogeneity = false,
                         kwargs...)

Convert `prob` into a deterministic mean-field (Kurtz fluid-limit)
`SciMLBase.ODEProblem`.

- For pure Markov models, lowers `prob.system` directly via Catalyst.
- For integer-shape `Gamma`/`Erlang` dwells, pass `expand_erlang = true` for
  the exact Erlang linear-chain mean-field ODE. Stage rates are evaluated
  numerically at `prob.p`; to change dwell parameters, call
  `ODEProblem(remake(prob; p = ...); expand_erlang = true)`.
- For general non-exponential dwells, pass `approximate = :markov_surrogate` or
  `approximate = :erlang`.
- When `continuous_flow::ContinuousFlow` is supplied, constructs a coupled
  mean-field ODE on `[u_species; xc]`.
"""
function SciMLBase.ODEProblem(prob::SellkeProblem;
                              expand_erlang::Bool = false,
                              approximate::Symbol = :none,
                              max_stages::Int = 50,
                              continuous_flow::Union{Nothing, ContinuousFlow} = nothing,
                              allow_heterogeneity::Bool = false,
                              kwargs...)
    eff_cf = _resolve_problem_flow(prob, continuous_flow)
    tr = _analyze_conversion_traits(prob; continuous_flow = eff_cf)
    _validate_conversion_common(prob, tr, "ODEProblem";
                                exact_target = false,
                                expand_erlang = expand_erlang,
                                approximate = approximate,
                                force_counts = true,
                                allow_heterogeneity = allow_heterogeneity,
                                allow_continuous_flow = true)

    low = _lower_to_markov_system(prob; expand_erlang = expand_erlang,
                                  approximate = approximate,
                                  max_stages = max_stages, for_fluid = true,
                                  apply_het_means = allow_heterogeneity && tr.has_heterogeneity)

    if eff_cf === nothing
        return SciMLBase.ODEProblem(low.rn, low.u0_pairs, prob.tspan, low.p_pairs; kwargs...)
    end

    # Coupled mean-field ODE combining deterministic mass-action drift (`oderatelaw`) with ContinuousFlow
    if eff_cf.jump_affect! !== nothing
        throw(ArgumentError("Cannot convert a `ContinuousFlow` with discrete `jump_affect!` callbacks into a continuous `ODEProblem`; use `SellkeHybrid(...)`, `JumpProblem(...)`, or `to_pdmp_problem(...)` instead."))
    end
    ad_low, ode_rates! = if low.expanded
        al = adapt_reaction_system(low.rn)
        (al, _compile_ode_ratelaws(al, low.p_pairs))
    else
        al = prob.report.structural.adapted
        (al, _compile_ode_ratelaws(al, prob.report.param_values))
    end
    n_sp = length(ad_low.species)
    n_rx = length(ad_low.reactions)
    n_xc = length(eff_cf.u0)
    is_exp = low.expanded
    stage_to_orig = low.stage_to_orig
    n_orig = low.n_orig

    # Precompute stoichiometry and map driven group IDs from ORIGINAL prob.report via low.orig_rx_idxs!
    nets = [rx.net for rx in ad_low.reactions]
    rx_gid = zeros(Int, n_rx)
    if eff_cf.hazard_multiplier !== nothing
        dp_orig = _get_cached_driven_plan(prob.report, prob.exit_grouping)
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
    hm = eff_cf.hazard_multiplier
    cf_f! = eff_cf.f!
    # Apply mean [infectivity] weights to @flow hazard multipliers when `allow_heterogeneity = true`
    cf_inf_means = ones(Float64, n_orig)
    has_nonunit_cf_inf = false
    if allow_heterogeneity && tr.has_heterogeneity
        _, inf_dists_cf = _get_cached_het_dists(prob.report)
        for i in 1:n_orig
            if inf_dists_cf[i] !== nothing
                m = _dist_mean_safe(inf_dists_cf[i])
                if isfinite(m) && m > 0.0 && m != 1.0
                    cf_inf_means[i] = m
                    has_nonunit_cf_inf = true
                end
            end
        end
    end

    # Validate accepted-state hazard multipliers at initial condition t0 (and on accepted ODE steps
    # for declarative `_FlowHazardMult`, while clamping transient RK trial-stage undershoots in RHS).
    used_gids = sort!(unique(g for g in rx_gid if g > 0))
    function _validate_accepted_hm(u_acc, t_acc, neg_tol::Float64 = 1e-12)
        hm === nothing && return nothing
        xd_a = @view u_acc[1:n_sp]
        xc_a = @view u_acc[(n_sp + 1):(n_sp + n_xc)]
        xd_cf_a = is_exp ? _project_expanded_state!(zeros(eltype(u_acc), n_orig), xd_a, stage_to_orig) : xd_a
        xd_cf_eff_a = has_nonunit_cf_inf ? eltype(u_acc)[xd_cf_a[i] * cf_inf_means[i] for i in 1:n_orig] : xd_cf_a
        for gid in used_gids
            xd_hm_a = (hm isa _FlowHazardMult && hm.use_raw_xd[gid]) ? xd_cf_a : xd_cf_eff_a
            mv = hm(xc_a, xd_hm_a, gid, t_acc)
            mv_p = _primal_f64(mv)
            if !isfinite(mv_p) || mv_p < -neg_tol
                throw(DomainError(mv, "ContinuousFlow hazard_multiplier returned invalid value $mv at t=$t_acc for group $gid."))
            end
        end
        return nothing
    end
    _validate_accepted_hm(u0_full, Float64(prob.tspan[1]))

    function _coupled_ode_rhs!(du, u, p, t)
        xd = @view u[1:n_sp]
        xc = @view u[(n_sp + 1):(n_sp + n_xc)]
        dxd = @view du[1:n_sp]
        dxc = @view du[(n_sp + 1):(n_sp + n_xc)]
        fill!(dxd, zero(eltype(du)))
        Tr = promote_type(eltype(u), eltype(du), typeof(t))
        rates_local = Vector{Tr}(undef, n_rx)
        ode_rates!(rates_local, xd, t)
        xd_cf = if is_exp
            xd_o = Vector{Tr}(undef, n_orig)
            _project_expanded_state!(xd_o, xd, stage_to_orig)
            xd_o
        else
            xd
        end
        xd_cf_eff = if has_nonunit_cf_inf
            Tr[xd_cf[i] * cf_inf_means[i] for i in 1:n_orig]
        else
            xd_cf
        end
        @inbounds for r in 1:n_rx
            rate_r = rates_local[r]
            if hm !== nothing && rx_gid[r] > 0
                gid = rx_gid[r]
                xd_hm = (hm isa _FlowHazardMult && hm.use_raw_xd[gid]) ? xd_cf : xd_cf_eff
                mv = hm(xc, xd_hm, gid, t)
                mv_p = _primal_f64(mv)
                if !isfinite(mv_p) || (!(hm isa _FlowHazardMult) && mv_p < -1e-12)
                    throw(DomainError(mv, "ContinuousFlow hazard_multiplier returned invalid value $mv at t=$t for group $gid."))
                end
                rate_r = mv_p >= 0.0 ? rate_r * mv : zero(rate_r * mv)
            end
            for (si, dn) in nets[r]
                dxd[si] += dn * rate_r
            end
        end
        cf_f!(dxc, xc, xd_cf, t)
        return nothing
    end

    if hm isa _FlowHazardMult && !isempty(used_gids)
        hm_cb = SciMLBase.DiscreteCallback(
            (u, t, integrator) -> true,
            integrator -> begin
                nt = (hasproperty(integrator, :opts) && hasproperty(integrator.opts, :abstol)) ?
                     max(1e-12, 100.0 * Float64(maximum(integrator.opts.abstol))) : 1e-12
                _validate_accepted_hm(integrator.u, integrator.t, nt)
                if !(integrator isa NamedTuple)
                    try SciMLBase.u_modified!(integrator, false) catch end
                end
            end;
            save_positions = (false, false),
        )
        if haskey(kwargs, :callback) && kwargs[:callback] !== nothing
            cb_comb = SciMLBase.CallbackSet(hm_cb, kwargs[:callback])
            kw_nocb = Base.structdiff(NamedTuple(kwargs), (callback = nothing,))
            return SciMLBase.ODEProblem(_coupled_ode_rhs!, u0_full, prob.tspan; callback = cb_comb, kw_nocb...)
        end
        kw_nocb = haskey(kwargs, :callback) ? Base.structdiff(NamedTuple(kwargs), (callback = nothing,)) : NamedTuple(kwargs)
        return SciMLBase.ODEProblem(_coupled_ode_rhs!, u0_full, prob.tspan; callback = hm_cb, kw_nocb...)
    end
    return SciMLBase.ODEProblem(_coupled_ode_rhs!, u0_full, prob.tspan; kwargs...)
end

"""
    to_ode_problem(prob::SellkeProblem; kwargs...) -> SciMLBase.ODEProblem

Functional alias for `ODEProblem(prob; kwargs...)`.
"""
to_ode_problem(prob::SellkeProblem; kwargs...) = SciMLBase.ODEProblem(prob; kwargs...)

"""
    SciMLBase.SDEProblem(prob::SellkeProblem;
                         expand_erlang = false,
                         approximate = :none,
                         max_stages = 50,
                         allow_heterogeneity = false,
                         kwargs...)

Convert `prob` into a chemical Langevin `SciMLBase.SDEProblem`.
Supports exact Erlang linear-chain expansion (`expand_erlang = true`) or
explicit moment-matched surrogates (`approximate = :markov_surrogate` / `:erlang`).
"""
function SciMLBase.SDEProblem(prob::SellkeProblem;
                              expand_erlang::Bool = false,
                              approximate::Symbol = :none,
                              max_stages::Int = 50,
                              allow_heterogeneity::Bool = false,
                              kwargs...)
    tr = _analyze_conversion_traits(prob)
    _validate_conversion_common(prob, tr, "SDEProblem";
                                exact_target = false,
                                expand_erlang = expand_erlang,
                                approximate = approximate,
                                force_counts = true,
                                allow_heterogeneity = allow_heterogeneity,
                                allow_continuous_flow = false)

    low = _lower_to_markov_system(prob; expand_erlang = expand_erlang,
                                  approximate = approximate,
                                  max_stages = max_stages, for_fluid = true,
                                  apply_het_means = allow_heterogeneity && tr.has_heterogeneity)
    return SciMLBase.SDEProblem(low.rn, low.u0_pairs, prob.tspan, low.p_pairs; kwargs...)
end

"""
    to_sde_problem(prob::SellkeProblem; kwargs...) -> SciMLBase.SDEProblem

Functional alias for `SDEProblem(prob; kwargs...)`.
"""
to_sde_problem(prob::SellkeProblem; kwargs...) = SciMLBase.SDEProblem(prob; kwargs...)

# ---------------------------------------------------------------------------
# Core Converter: O(1)-in-N Chain-Binomial DiscreteProblem & SellkeChainBinomial
# ---------------------------------------------------------------------------

struct _ChainBinomialParams{CP, RNG}
    cp::CP
    n_sp::Int
    n_rx::Int
    dt::Float64
    t0::Float64
    hazard_mode::Symbol
    # Outgoing single-substrate reactions grouped by source compartment
    out_rxs::Vector{Vector{Int}}
    # Pure entry reactions (no consumed substrate)
    entry_rxs::Vector{Int}
    # Net stoichiometry per reaction
    nets::Vector{Vector{Pair{Int, Int}}}
    # Required substrates (species_idx => stoich) per reaction
    substrates::Vector{Vector{Pair{Int, Int}}}
    # Precomputed Reed-Frost / probability info per reaction (length n_rx, used in :probability mode)
    prob_info::Vector{_DiscreteProbRxInfo}
    # Lazy builder for :probability mode when overriding an :exp_survival DiscreteProblem
    prob_info_fn::Any
    # Scratch buffers
    rates_buf::Vector{Float64}
    h_buf::Vector{Float64}
    p_buf::Vector{Float64}
    m_buf::Vector{Int}
    rx_counts::Vector{Int}
    species_names::Vector{Symbol}
    rng::RNG
    rng_lock::ReentrantLock
    last_t::Base.RefValue{Float64}
end

function _build_all_discrete_prob_info(ad::AdaptedSystem, sc::StructuralClassification,
                                       param_values::Dict{Any, Float64})::Vector{_DiscreteProbRxInfo}
    return _build_discrete_prob_info(ad, sc, collect(1:length(ad.reactions)), param_values)
end

# Fast zero-allocation sequential conditional Binomial sampler (replaces Multinomial allocations)
@inline function _sample_multinomial_seq!(counts::Vector{Int}, rxs::Vector{Int},
                                          h_buf::Vector{Float64}, H_tot::Float64,
                                          m_tot::Int, nr::Int, rng::Random.AbstractRNG)
    last_pos = 0
    @inbounds for k in nr:-1:1
        if h_buf[k] > 0.0
            last_pos = k
            break
        end
    end
    last_pos == 0 && return nothing
    rem = m_tot
    h_rem = H_tot
    @inbounds for k in 1:(last_pos - 1)
        rem == 0 && break
        hk = h_buf[k]
        if hk <= 0.0
            continue
        end
        if hk >= h_rem
            counts[rxs[k]] = rem
            rem = 0
            break
        end
        pk = clamp(hk / h_rem, 0.0, 1.0)
        mk = pk == 0.0 ? 0 : (pk == 1.0 ? rem : rand(rng, Binomial(rem, pk)))
        counts[rxs[k]] = mk
        rem -= mk
        h_rem -= hk
    end
    if rem > 0
        @inbounds counts[rxs[last_pos]] = rem
    end
    return nothing
end

@inline function _cb_rx_enabled(subs::Vector{Pair{Int, Int}}, u::AbstractVector{Int})::Bool
    @inbounds for (si, st) in subs
        u[si] < st && return false
    end
    return true
end

function _chain_binomial_step!(u_next::AbstractVector{Int}, u::AbstractVector{Int},
                               cb::_ChainBinomialParams, t::Real)
    n_sp = cb.n_sp
    n_rx = cb.n_rx
    dt_nom = cb.dt
    rng = cb.rng
    rates = cb.rates_buf
    counts = cb.rx_counts
    fill!(counts, 0)

    # SciML DiscreteProblem / FunctionMap passes t = t_{n+1}; infer actual step width `dt`
    # so shortened final steps, tstops, and custom `FunctionMap(; dt=...)` steps stay exact!
    t_f = Float64(t)
    tol_t = max(1e-12 * dt_nom, 8.0 * eps(max(abs(cb.t0), abs(t_f), dt_nom)))
    prev_t = cb.last_t[]
    t_eval = if isfinite(prev_t) && t_f > prev_t
        prev_t
    else
        te = t_f - dt_nom
        if t_f > cb.t0 && te < cb.t0
            te = cb.t0
        end
        snap_tol = min(0.25 * dt_nom, 4.0 * eps(max(abs(cb.t0), dt_nom)))
        if abs(te - cb.t0) <= snap_tol
            te = cb.t0
        end
        te
    end
    dt = max(0.0, t_f - t_eval)
    cb.last_t[] = t_f
    if dt <= 0.0 || (cb.hazard_mode === :probability && dt < dt_nom - min(0.25 * dt_nom, tol_t))
        @inbounds for i in 1:n_sp
            u_next[i] = u[i]
        end
        return u_next
    end
    cb.cp(rates, u, t_eval)

    # 1. Sample exits per compartment (strictly <= u[s], so u_next >= 0 ALWAYS!)
    @inbounds for s in 1:n_sp
        us = u[s]
        us <= 0 && continue
        rxs = cb.out_rxs[s]
        nr = length(rxs)
        nr == 0 && continue

        if cb.hazard_mode === :exp_survival
            us_f = Float64(us)
            H_tot = 0.0
            for k in 1:nr
                r_idx = rxs[k]
                if _cb_rx_enabled(cb.substrates[r_idx], u)
                    rv_r = rates[r_idx]
                    if !isfinite(rv_r) || rv_r < -1e-12
                        throw(DomainError(rv_r, "Reaction propensity for reaction $r_idx returned invalid value $rv_r at t=$t_eval."))
                    end
                    hr = rv_r > 0.0 ? (rv_r / us_f) : 0.0
                    isfinite(hr) || throw(DomainError(hr, "Per-capita hazard for reaction $r_idx overflowed to $hr at t=$t_eval."))
                else
                    hr = 0.0
                end
                cb.h_buf[k] = hr
                H_tot += hr
            end
            isfinite(H_tot) || throw(DomainError(H_tot, "Total per-capita exit hazard overflowed to $H_tot at t=$t_eval."))
            H_tot <= 0.0 && continue
            p_tot = clamp(-expm1(-H_tot * dt), 0.0, 1.0)
            m_tot = p_tot == 0.0 ? 0 : (p_tot == 1.0 ? us : rand(rng, Binomial(us, p_tot)))
            m_tot == 0 && continue
            if nr == 1
                counts[rxs[1]] = m_tot
            else
                _sample_multinomial_seq!(counts, rxs, cb.h_buf, H_tot, m_tot, nr, rng)
            end
        else
            # hazard_mode === :probability (exact Reed-Frost / survival-linked probabilities)
            Λ_tot = 0.0
            n_inf = 0
            us_f = Float64(us)
            for k in 1:nr
                r_idx = rxs[k]
                if !_cb_rx_enabled(cb.substrates[r_idx], u)
                    cb.h_buf[k] = 0.0
                    continue
                end
                info = cb.prob_info[r_idx]
                lam = if info.is_linear_pairwise
                    l_acc = 0.0
                    if !info.time_dep
                        for j in eachindex(info.donor_sps)
                            nd = u[info.donor_sps[j]]
                            nd > 0 || continue
                            le = info.log_escapes[j]
                            if isinf(le)
                                l_acc = Inf
                                break
                            end
                            l_acc += le * nd
                        end
                    else
                        for j in eachindex(info.donor_sps)
                            nd = u[info.donor_sps[j]]
                            nd > 0 || continue
                            pj = Float64(info.coeff_fns[j](t_eval))
                            (isfinite(pj) && 0.0 <= pj <= 1.0) ||
                                throw(DomainError(pj, "DiscreteProblem(hazard_mode=:probability): per-contact probability must lie in [0, 1]; got $pj."))
                            le = reed_frost_rate(pj)
                            if isinf(le)
                                l_acc = Inf
                                break
                            end
                            l_acc += le * nd
                        end
                    end
                    l_acc
                else
                    p_val = rates[r_idx] / us_f
                    (isfinite(p_val) && 0.0 <= p_val <= 1.0) ||
                        throw(DomainError(p_val, "DiscreteProblem(hazard_mode=:probability): per-capita probability must lie in [0, 1]; got $p_val."))
                    reed_frost_rate(p_val)
                end
                if isinf(lam)
                    n_inf += 1
                end
                cb.h_buf[k] = lam
                Λ_tot += lam
            end
            if n_inf > 0
                # Certainty (p == 1) competing exits strictly dominate finite exits;
                # split `us` uniformly across all certainty exits via sequential Binomials.
                rem = us
                inf_rem = n_inf
                for k in 1:nr
                    rem == 0 && break
                    isinf(cb.h_buf[k]) || continue
                    if inf_rem == 1
                        counts[rxs[k]] = rem
                        rem = 0
                        break
                    else
                        mk = rand(rng, Binomial(rem, 1.0 / Float64(inf_rem)))
                        counts[rxs[k]] = mk
                        rem -= mk
                        inf_rem -= 1
                    end
                end
                continue
            end
            Λ_tot <= 0.0 && continue
            p_tot = clamp(-expm1(-Λ_tot), 0.0, 1.0)
            m_tot = p_tot == 0.0 ? 0 : (p_tot == 1.0 ? us : rand(rng, Binomial(us, p_tot)))
            m_tot == 0 && continue
            if nr == 1
                counts[rxs[1]] = m_tot
            else
                _sample_multinomial_seq!(counts, rxs, cb.h_buf, Λ_tot, m_tot, nr, rng)
            end
        end
    end

    # 2. Sample pure entry reactions (births, immigration, shedding) via Poisson(a_r * dt)
    @inbounds for r_idx in cb.entry_rxs
        _cb_rx_enabled(cb.substrates[r_idx], u) || continue
        rv_e = rates[r_idx]
        if !isfinite(rv_e) || rv_e < -1e-12
            throw(DomainError(rv_e, "Entry reaction propensity for reaction $r_idx returned invalid value $rv_e at t=$t_eval."))
        end
        lam = (rv_e > 0.0 ? rv_e : 0.0) * dt
        isfinite(lam) || throw(DomainError(lam, "Entry reaction Poisson mean overflowed to $lam at t=$t_eval."))
        if lam >= 9.0e18
            throw(OverflowError("SellkeChainBinomial entry reaction Poisson mean $lam exceeds Int range at t=$t_eval."))
        elseif lam > 0.0
            counts[r_idx] = rand(rng, Poisson(lam))
        end
    end

    # 3. Apply simultaneous net stoichiometry updates with checked Int128 accumulation (R24-H2)
    u_acc = Vector{Int128}(undef, n_sp)
    @inbounds for i in 1:n_sp
        u_acc[i] = Int128(u[i])
    end
    @inbounds for r in 1:n_rx
        c = counts[r]
        c == 0 && continue
        c128 = Int128(c)
        for (si, dn) in cb.nets[r]
            u_acc[si] += Int128(dn) * c128
        end
    end
    @inbounds for i in 1:n_sp
        v = u_acc[i]
        if v > Int128(typemax(Int)) || v < Int128(typemin(Int))
            throw(OverflowError("SellkeChainBinomial stoichiometry update for species $i overflowed Int (got $v at t=$t_eval)."))
        end
        u_next[i] = Int(v)
    end
    return u_next
end

function _get_cached_discrete_template(prob::SellkeProblem, hm::Symbol, expand_erlang::Bool,
                                       approximate::Symbol, max_stages::Int)
    key = (hm, expand_erlang, approximate, max_stages)
    c = prob.report.cache
    tpl_fast = Base.@lock c.lock get(c.discrete_plans, key, nothing)
    tpl_fast !== nothing && return tpl_fast
    return Base.@lock _SYMBOLICS_LOCK begin
        tpl_fast2 = Base.@lock c.lock get(c.discrete_plans, key, nothing)
        tpl_fast2 !== nothing && return tpl_fast2
        low = _lower_to_markov_system(prob; expand_erlang = expand_erlang,
                                      approximate = approximate,
                                      max_stages = max_stages, for_fluid = false)
        prob_low = low.expanded ?
            SellkeProblem(low.rn, low.u0_pairs, prob.tspan, low.p_pairs; equivalence = :counts) :
            prob
        rep_low = prob_low.report
        sc_low = rep_low.structural
        ad_low = sc_low.adapted
        cp = _get_cached_propensities(rep_low)
        n_sp = length(ad_low.species)
        n_rx = length(ad_low.reactions)
        out_rxs = [Int[] for _ in 1:n_sp]
        entry_rxs = Int[]
        nets = [rx.net for rx in ad_low.reactions]
        substrates = [rx.substrates for rx in ad_low.reactions]
        for (r_idx, rx) in enumerate(ad_low.reactions)
            src = 0
            for (si, dn) in rx.net
                if dn < 0
                    src = si
                    break
                end
            end
            if src == 0
                push!(entry_rxs, r_idx)
            else
                push!(out_rxs[src], r_idx)
            end
        end
        prob_info = hm === :probability ?
            _build_all_discrete_prob_info(ad_low, sc_low, rep_low.param_values) :
            _DiscreteProbRxInfo[]
        max_out = max(1, maximum(length, out_rxs))
        first_stage_idx = Int[findfirst(==(i), low.stage_to_orig)::Int for i in 1:low.n_orig]
        # Store branch-entry stage indices & weights directly from lowering metadata (no fragile regex!)
        branch_entry_stages = Vector{Vector{Tuple{Int, Float64}}}(undef, low.n_orig)
        sp_name_to_idx = Dict{Symbol, Int}(nm => idx for (idx, nm) in enumerate(ad_low.species_names))
        for i in 1:low.n_orig
            b_entries = Tuple{Int, Float64}[]
            for (b_nm, b_prob) in low.branch_entry_stage_names[i]
                st_idx = get(sp_name_to_idx, b_nm, 0)
                st_idx > 0 && push!(b_entries, (st_idx, b_prob))
            end
            branch_entry_stages[i] = b_entries
        end
        tpl = (cp = cp, n_sp = n_sp, n_rx = n_rx, out_rxs = out_rxs, entry_rxs = entry_rxs,
               nets = nets, substrates = substrates, prob_info = prob_info, max_out = max_out,
               species_names = copy(ad_low.species_names), expanded = low.expanded,
               first_stage_idx = first_stage_idx, branch_entry_stages = branch_entry_stages,
               ad_low = ad_low, sc_low = sc_low, param_values = rep_low.param_values)
        Base.@lock c.lock begin
            c.discrete_plans[key] = tpl
        end
        tpl
    end
end

"""
    SciMLBase.DiscreteProblem(prob::SellkeProblem;
                              dt = 1.0,
                              hazard_mode = :exp_survival,
                              expand_erlang = false,
                              approximate = :none,
                              max_stages = 50,
                              force_counts = false,
                              rng = nothing,
                              kwargs...)

Convert a well-mixed `SellkeProblem` into an `O(1)`-in-`N` vectorized
chain-binomial / multinomial `SciMLBase.DiscreteProblem` (matching
`SellkeDiscrete(; dt, hazard_mode)`).

- `hazard_mode = :exp_survival` (default; alias `:rate`): uses exact survival
  probability `p_step = 1 - exp(-H * dt)` per compartment, guaranteeing
  `u(t) >= 0` for any `dt > 0`.
- `hazard_mode = :probability`: exact Reed–Frost chain-binomial
  `q_t = (1 - p)^I_t` (validates `p ∈ [0, 1]`).
- Solve with `solve(dprob, SellkeChainBinomial())` (built-in, zero extra
  dependencies) or any SciML `DiscreteProblem` solver such as `FunctionMap()`.
"""
function SciMLBase.DiscreteProblem(prob::SellkeProblem;
                                   dt::Real = 1.0,
                                   hazard_mode::Symbol = :exp_survival,
                                   expand_erlang::Bool = false,
                                   approximate::Symbol = :none,
                                   max_stages::Int = 50,
                                   force_counts::Bool = false,
                                   rng = nothing,
                                   kwargs...)
    dtf = Float64(dt)
    (isfinite(dtf) && dtf > 0.0) ||
        throw(ArgumentError("DiscreteProblem conversion requires finite dt > 0; got $dt."))
    hm = hazard_mode === :rate ? :exp_survival : hazard_mode
    (hm === :exp_survival || hm === :probability) ||
        throw(ArgumentError("`hazard_mode` must be `:exp_survival` (or `:rate`) or `:probability`; got `:$hazard_mode`."))

    tr = _analyze_conversion_traits(prob)
    if hm === :probability && (tr.has_nonexp || tr.has_any_auto_override)
        throw(ArgumentError("`DiscreteProblem(prob; hazard_mode = :probability)` cannot lower explicit continuous dwell distributions (including `with_sellke` overrides or Erlang/surrogate stage rates, which are continuous-time hazards rather than per-step probabilities). Use `hazard_mode = :exp_survival` or solve natively with `SellkeDiscrete`."))
    end
    _validate_conversion_common(prob, tr, "DiscreteProblem";
                                exact_target = true,
                                expand_erlang = expand_erlang,
                                approximate = approximate,
                                force_counts = force_counts,
                                allow_heterogeneity = false,
                                allow_continuous_flow = false,
                                require_single_substrate = true)

    # Lightweight O(n_sp) u0 expansion using cached first_stage_idx (zero ReactionSystem rebuild!)
    tpl = _get_cached_discrete_template(prob, hm, expand_erlang, approximate, max_stages)
    u0_vec = if !tpl.expanded
        copy(prob.u0)
    else
        uv = zeros(Int, tpl.n_sp)
        @inbounds for i in eachindex(prob.u0)
            ni = prob.u0[i]
            ni > 0 || continue
            b_entries = tpl.branch_entry_stages[i]
            if isempty(b_entries)
                uv[tpl.first_stage_idx[i]] = ni
            else
                exact_sh = Float64[ni * w for (_, w) in b_entries]
                alloc_b = Int[floor(Int, sh) for sh in exact_sh]
                rem_b = ni - sum(alloc_b)
                if rem_b > 0
                    ord_b = sortperm(Float64[exact_sh[bi] - alloc_b[bi] for bi in eachindex(b_entries)]; rev = true)
                    for rr in 1:rem_b
                        alloc_b[ord_b[rr]] += 1
                    end
                end
                for (bi, (st_idx, _)) in enumerate(b_entries)
                    uv[st_idx] = alloc_b[bi]
                end
            end
        end
        uv
    end
    if rng === nothing && !(prob.noise isa SellkeNoise)
        throw(ArgumentError("`prob.noise` (`$(typeof(prob.noise))`) is not a standard PRNG `SellkeNoise` tape and cannot be consumed by `DiscreteProblem`; use `SellkeDiscrete()` or pass an explicit `rng`."))
    end
    use_rng = rng === nothing ? Random.Xoshiro(_noise_seed(prob.noise) ⊻ (_noise_replicate(prob.noise) * 0x9e3779b97f4a7c15)) : rng
    has_nonexp_or_ov = tr.has_nonexp || tr.has_any_auto_override
    prob_info_fn = () -> begin
        if has_nonexp_or_ov
            throw(ArgumentError("`SellkeChainBinomial(hazard_mode = :probability)` cannot lower explicit continuous dwell distributions (including `with_sellke` overrides or Erlang/surrogate stage rates)."))
        end
        return Base.@lock _SYMBOLICS_LOCK _build_all_discrete_prob_info(tpl.ad_low, tpl.sc_low, tpl.param_values)
    end

    cb = _ChainBinomialParams(
        tpl.cp, tpl.n_sp, tpl.n_rx, dtf, Float64(prob.tspan[1]), hm,
        tpl.out_rxs, tpl.entry_rxs, tpl.nets, tpl.substrates, tpl.prob_info, prob_info_fn,
        Vector{Float64}(undef, tpl.n_rx),
        Vector{Float64}(undef, tpl.max_out),
        Vector{Float64}(undef, tpl.max_out),
        Vector{Int}(undef, tpl.max_out),
        Vector{Int}(undef, tpl.n_rx),
        tpl.species_names,
        use_rng,
        ReentrantLock(),
        Ref(NaN),
    )

    init_cb = SciMLBase.DiscreteCallback(
        _ChainBinomialInitCond(),
        integrator -> nothing;
        initialize = (c, u, t, integrator) -> (integrator.p.last_t[] = Float64(t); SciMLBase.u_modified!(integrator, false); nothing),
        save_positions = (false, false),
    )
    kw_rest = haskey(kwargs, :callback) ? Base.structdiff(NamedTuple(kwargs), (callback = nothing,)) : NamedTuple(kwargs)
    cb_use = (haskey(kwargs, :callback) && kwargs[:callback] !== nothing) ? SciMLBase.CallbackSet(init_cb, kwargs[:callback]) : init_cb
    return SciMLBase.DiscreteProblem(_chain_binomial_step!, u0_vec, prob.tspan, cb; dt = dtf, callback = cb_use, kw_rest...)
end

struct _ChainBinomialInitCond end
(::_ChainBinomialInitCond)(u, t, integrator) = false

function _is_internal_cb_only(cb)::Bool
    cb === nothing && return true
    if cb isa SciMLBase.DiscreteCallback
        return cb.condition isa _ChainBinomialInitCond
    end
    return false
end

"""
    to_discrete_problem(prob::SellkeProblem; kwargs...) -> SciMLBase.DiscreteProblem

Functional alias for `DiscreteProblem(prob; kwargs...)`.
"""
to_discrete_problem(prob::SellkeProblem; kwargs...) = SciMLBase.DiscreteProblem(prob; kwargs...)

"""
    SellkeChainBinomial(; dt = nothing, hazard_mode = nothing,
                          expand_erlang = false, approximate = :none,
                          max_stages = 50, force_counts = false)

Built-in `O(1)`-in-`N` vectorized chain-binomial / multinomial solver that works
both on a converted `SciMLBase.DiscreteProblem` (`solve(dprob, SellkeChainBinomial())`)
and directly on a `SellkeProblem` (`solve(prob, SellkeChainBinomial(dt = 1.0))`)
with zero external solver dependencies.
"""
struct SellkeChainBinomial <: AbstractSellkeAlgorithm
    dt::Union{Nothing, Float64}
    hazard_mode::Union{Nothing, Symbol}
    expand_erlang::Bool
    approximate::Symbol
    max_stages::Int
    force_counts::Bool
end

function SellkeChainBinomial(; dt::Union{Nothing, Real} = nothing,
                             hazard_mode::Union{Nothing, Symbol} = nothing,
                             expand_erlang::Bool = false,
                             approximate::Symbol = :none,
                             max_stages::Int = 50,
                             force_counts::Bool = false)
    dtf = dt === nothing ? nothing : Float64(dt)
    if dtf !== nothing && !(isfinite(dtf) && dtf > 0.0)
        throw(ArgumentError("SellkeChainBinomial requires finite dt > 0; got $dt."))
    end
    hm = hazard_mode === :rate ? :exp_survival : hazard_mode
    if hm !== nothing && hm !== :exp_survival && hm !== :probability
        throw(ArgumentError("SellkeChainBinomial `hazard_mode` must be `:exp_survival` (or `:rate`), `:probability`, or `nothing`; got `:$hazard_mode`."))
    end
    return SellkeChainBinomial(dtf, hm, expand_erlang, approximate, max_stages, force_counts)
end

function SciMLBase.solve(dprob::SciMLBase.DiscreteProblem, alg::SellkeChainBinomial;
                         dt::Union{Nothing, Real} = nothing,
                         saveat = nothing,
                         rng = nothing,
                         seed::Union{Nothing, Integer} = nothing,
                         kwargs...)
    p = dprob.p
    dp_kwargs = dprob.kwargs
    allowed_cb_kws = (:save_events, :save_transmission_tree, :maxevents)
    allowed_dp_kws = (:callback, :dt, :saveat, :save_events, :save_transmission_tree, :maxevents)
    for k in keys(kwargs)
        if k === :callback
            if kwargs[:callback] !== nothing
                throw(ArgumentError("User `callback`s are not supported by `SellkeChainBinomial`; solve the `DiscreteProblem` with `FunctionMap()` or use `SellkeDiscrete()` / `SellkeHybrid()`."))
            end
        elseif !(k in allowed_cb_kws)
            throw(ArgumentError("Unsupported keyword argument `:$k` for `solve(::DiscreteProblem, ::SellkeChainBinomial)`."))
        end
    end
    # R24-L1: Validate stored dprob.kwargs as well as call-site kwargs
    for k in keys(dp_kwargs)
        if !(k in allowed_dp_kws)
            throw(ArgumentError("Unsupported stored `DiscreteProblem` keyword argument `:$k` for `solve(::DiscreteProblem, ::SellkeChainBinomial)`."))
        end
    end
    if haskey(dp_kwargs, :callback) && !_is_internal_cb_only(dp_kwargs[:callback])
        throw(ArgumentError("User `callback`s stored on `DiscreteProblem` are not supported by `SellkeChainBinomial`; solve the `DiscreteProblem` with `FunctionMap()` or use `SellkeDiscrete()` / `SellkeHybrid()`."))
    end
    save_ev_eff = haskey(kwargs, :save_events) ? kwargs[:save_events] : get(dp_kwargs, :save_events, false)
    save_tt_eff = haskey(kwargs, :save_transmission_tree) ? kwargs[:save_transmission_tree] : get(dp_kwargs, :save_transmission_tree, false)
    maxev_eff = haskey(kwargs, :maxevents) ? kwargs[:maxevents] : get(dp_kwargs, :maxevents, nothing)
    if save_ev_eff === true || save_tt_eff === true
        throw(ArgumentError("`SellkeChainBinomial` is an aggregate O(1)-in-N chain-binomial solver and does not support `save_events = true` or `save_transmission_tree = true`; use `SellkeDiscrete()` instead."))
    end
    if maxev_eff !== nothing
        throw(ArgumentError("`maxevents` is not supported on aggregate `SellkeChainBinomial()`; use `SellkeDiscrete()` or `SellkeIndividual()`."))
    end
    saveat_use = saveat !== nothing ? saveat : get(dp_kwargs, :saveat, nothing)
    dt_use = if dt !== nothing
        Float64(dt)
    elseif alg.dt !== nothing
        alg.dt
    elseif haskey(dp_kwargs, :dt) && dp_kwargs[:dt] !== nothing
        Float64(dp_kwargs[:dt])
    elseif p isa _ChainBinomialParams
        p.dt
    else
        1.0
    end
    (isfinite(dt_use) && dt_use > 0.0) ||
        throw(ArgumentError("SellkeChainBinomial requires finite dt > 0; got $dt_use."))

    # ALWAYS allocate per-solve scratch buffers & independent RNG for 100% thread safety!
    p_run = if p isa _ChainBinomialParams
        hm_use = alg.hazard_mode !== nothing ? alg.hazard_mode : p.hazard_mode
        pinfo_use = if hm_use === :probability && isempty(p.prob_info)
            p.prob_info_fn()
        else
            p.prob_info
        end
        run_rng = if rng !== nothing
            rng
        elseif seed !== nothing
            Random.Xoshiro(seed % UInt64)
        else
            child_seed = Base.@lock p.rng_lock rand(p.rng, UInt64)
            Random.Xoshiro(child_seed)
        end
        _ChainBinomialParams(
            p.cp, p.n_sp, p.n_rx, dt_use, Float64(dprob.tspan[1]), hm_use,
            p.out_rxs, p.entry_rxs, p.nets, p.substrates, pinfo_use, p.prob_info_fn,
            similar(p.rates_buf), similar(p.h_buf), similar(p.p_buf),
            similar(p.m_buf), similar(p.rx_counts), p.species_names, run_rng,
            p.rng_lock, Ref(Float64(dprob.tspan[1])),
        )
    else
        p
    end

    t0 = Float64(dprob.tspan[1])
    t1 = Float64(dprob.tspan[2])
    (isfinite(t0) && isfinite(t1) && t1 >= t0) ||
        throw(ArgumentError("SellkeChainBinomial requires finite tspan `(t0, t1)` with `t1 >= t0`."))
    ΔT = t1 - t0
    if ΔT > 0.0 && (t0 + dt_use <= t0 || t1 - dt_use >= t1)
        throw(DomainError(dt_use, "SellkeChainBinomial time step dt=$dt_use is below Float64 resolution on tspan=($t0, $t1); cannot advance without zero-width steps."))
    end
    step_range_cb = _build_discrete_step_range(t0, dt_use, t1)
    if ΔT == 0.0
        n_full = 0
        has_partial = false
    elseif step_range_cb !== nothing
        n_full = max(0, length(step_range_cb) - 1)
        has_partial = Float64(step_range_cb[end]) < t1
    else
        q_steps = ΔT / dt_use
        (isfinite(q_steps) && q_steps < Float64(typemax(Int) - 2)) ||
            throw(DomainError(dt_use, "SellkeChainBinomial step count $(q_steps) on tspan=($t0, $t1) exceeds Int range."))
        n_full = max(0, floor(Int, q_steps))
        while n_full < typemax(Int) - 1
            t_try = t0 + Float64(n_full + 1) * dt_use
            (isfinite(t_try) && t_try > t0 + Float64(n_full) * dt_use && t_try <= t1) || break
            n_full += 1
        end
        has_partial = (t0 + Float64(n_full) * dt_use) < t1
    end
    total_steps = n_full + (has_partial ? 1 : 0)

    u_cur = copy(dprob.u0)
    u_next = similar(u_cur)
    f_step = dprob.f

    save_all = saveat_use === nothing
    save_grid_cb = _build_save_grid(saveat_use, t0, t1)
    save_times = save_grid_cb === nothing ? Float64[] : save_grid_cb
    ts = Float64[]
    us = Vector{typeof(u_cur)}()
    next_save_idx = 1

    if save_all
        sizehint!(ts, total_steps + 1)
        sizehint!(us, total_steps + 1)
        push!(ts, t0)
        push!(us, copy(u_cur))
    else
        while next_save_idx <= length(save_times) && save_times[next_save_idx] <= t0
            push!(ts, save_times[next_save_idx])
            push!(us, copy(u_cur))
            next_save_idx += 1
        end
    end

    t_cur = t0
    for step in 1:total_steps
        is_last_partial = (step > n_full)
        t_next = is_last_partial ? t1 : _discrete_step_time(step_range_cb, t0, dt_use, step, t1)
        if t_next <= t_cur
            throw(DomainError(dt_use, "SellkeChainBinomial time step dt=$dt_use stalled at t=$t_cur (t_next=$t_next)."))
        end
        # In :probability (discrete-generation) mode, a partial remainder < dt before the next
        # generation tick does not execute a full generation transition; advance time with state unchanged.
        if is_last_partial && p_run isa _ChainBinomialParams && p_run.hazard_mode === :probability
            copyto!(u_next, u_cur)
        else
            p_step = if is_last_partial && p_run isa _ChainBinomialParams
                _ChainBinomialParams(
                    p_run.cp, p_run.n_sp, p_run.n_rx, t_next - t_cur, p_run.t0, p_run.hazard_mode,
                    p_run.out_rxs, p_run.entry_rxs, p_run.nets, p_run.substrates, p_run.prob_info, p_run.prob_info_fn,
                    p_run.rates_buf, p_run.h_buf, p_run.p_buf, p_run.m_buf, p_run.rx_counts,
                    p_run.species_names, p_run.rng, p_run.rng_lock, Ref(t_cur),
                )
            else
                if p_run isa _ChainBinomialParams
                    p_run.last_t[] = t_cur
                end
                p_run
            end
            if SciMLBase.isinplace(dprob)
                f_step(u_next, u_cur, p_step, t_next)
            else
                u_next = f_step(u_cur, p_step, t_next)
            end
        end
        if save_all
            push!(ts, t_next)
            push!(us, copy(u_next))
        else
            while next_save_idx <= length(save_times) && save_times[next_save_idx] < t_next
                push!(ts, save_times[next_save_idx])
                push!(us, copy(u_cur))
                next_save_idx += 1
            end
            while next_save_idx <= length(save_times) && save_times[next_save_idx] <= t_next
                push!(ts, save_times[next_save_idx])
                push!(us, copy(u_next))
                next_save_idx += 1
            end
        end
        u_cur, u_next = u_next, u_cur
        t_cur = t_next
    end

    if !save_all
        while next_save_idx <= length(save_times)
            push!(ts, save_times[next_save_idx])
            push!(us, copy(u_cur))
            next_save_idx += 1
        end
    end

    return SciMLBase.build_solution(dprob, alg, ts, us;
                                    interp = SciMLBase.ConstantInterpolation(ts, us),
                                    retcode = SciMLBase.ReturnCode.Success)
end

function SciMLBase.__solve(dprob::SciMLBase.DiscreteProblem, alg::SellkeChainBinomial; kwargs...)
    return SciMLBase.solve(dprob, alg; kwargs...)
end

# ---------------------------------------------------------------------------
# JumpProcesses Extension Hook
# ---------------------------------------------------------------------------

"""
    to_jump_problem(prob::SellkeProblem, aggregator = nothing;
                    expand_erlang = false,
                    approximate = :none,
                    max_stages = 50,
                    continuous_flow = nothing,
                    force_counts = false,
                    save_positions = (false, false),
                    kwargs...)

Convert a `SellkeProblem` into a `JumpProcesses.JumpProblem` (specialized by
`ext/SellkeJumpProcessesExt.jl` when `JumpProcesses.jl` is loaded).

When `JumpProcesses` is loaded, `JumpProblem(prob, aggregator; ...)` is also available directly.
"""
function to_jump_problem(prob::SellkeProblem, aggregator = nothing; kwargs...)
    fn = _JUMP_BACKEND[]
    if fn !== nothing
        return fn(prob, aggregator; kwargs...)
    end
    throw(ArgumentError("`to_jump_problem` requires `JumpProcesses.jl` to be loaded (`using JumpProcesses`)."))
end

"""
    explain(prob::SellkeProblem; io::IO = stdout)

Print a human-readable diagnostic explaining how `Sellke.jl` classified `prob`:
its compilation level, driven vs. autonomous compartments, default `SellkeAuto()`
solver choice, any downgrade reasons, and exact/approximate external problem conversions.
"""
function explain(prob::SellkeProblem; io::IO = stdout)
    rep = prob.report
    sc = rep.structural
    ad = sc.adapted
    sps = ad.species_names
    meta = ad.system_metadata

    println(io, "SellkeProblem diagnostic summary")
    if meta !== nothing && !isempty(meta.description)
        println(io, "  Description          : ", meta.description)
    end
    println(io, "  Classification level : :", rep.level, " (equivalence = :", prob.equivalence, ")")
    println(io, "  Driven compartments  : ", isempty(sc.driven) ? "(none)" : join(string.(sps[sc.driven]), ", "))
    println(io, "  Autonomous compart.  : ", isempty(sc.autonomous) ? "(none)" : join(string.(sps[sc.autonomous]), ", "))
    if !isempty(sc.counter_indices)
        println(io, "  Counter species      : ", join(string.(sps[sc.counter_indices]), ", "))
    end
    if meta !== nothing && meta.flow_spec !== nothing
        println(io, "  Continuous @flow     : ", join(string.(meta.flow_spec.var_names), ", "))
    end
    obs_names = Base.@lock _SYMBOLICS_LOCK begin
        obs_eqs = try
            ModelingToolkitBase.observed(ad.system)
        catch
            Any[]
        end
        isempty(obs_eqs) ? Symbol[] : [_species_symbol(eq.lhs) for eq in obs_eqs]
    end
    if !isempty(obs_names)
        println(io, "  Observables          : ", join(string.(obs_names), ", "))
    end
    if meta !== nothing && !isempty(meta.param_bounds)
        b_strs = ["$k ∈ [$(v[1]), $(v[2])]" for (k, v) in sort!(collect(meta.param_bounds); by = first)]
        println(io, "  Parameter bounds     : ", join(b_strs, ", "))
    end
    if _has_problem_interventions(prob)
        ivs = prob.interventions
        if ivs isa InterventionProgram
            println(io, "  Interventions        : InterventionProgram ($(length(ivs.atoms)) atom(s), policy = :$(ivs.conflict_policy))")
        elseif ivs isa AbstractVector
            println(io, "  Interventions        : $(length(ivs)) ScheduledIntervention(s)")
        else
            println(io, "  Interventions        : ", typeof(ivs))
        end
    end
    if rep.level !== :unsupported
        auto_alg = _select_auto_alg(prob)
        println(io, "  SellkeAuto() engine  : ", typeof(auto_alg))
    else
        println(io, "  SellkeAuto() engine  : (unsupported)")
    end
    if !isempty(rep.reasons)
        println(io, "  Diagnostic reasons   :")
        for r in rep.reasons
            println(io, "    - ", r)
        end
    end
    creport = convertible_types(prob; include_unsupported = false)
    if !isempty(creport.candidates)
        println(io, "  Convertible targets  :")
        for c in creport.candidates
            opt = c.requires_option === nothing ? "" : " [$(c.requires_option)]"
            println(io, "    - ", c.target, " (", c.status, ")", opt)
        end
    end
    return nothing
end
