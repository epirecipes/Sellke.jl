# ===========================================================================
# Reference Reaction-Level Random Time Change (SellkeRTC — ADR-002)
# ===========================================================================

"""
    AbstractSellkeAlgorithm <: SciMLBase.AbstractSciMLAlgorithm

Abstract supertype for all `Sellke.jl` solver algorithms (`SellkeAuto`,
`SellkeFinalSize`, `SellkeIndividual`, `SellkeRTC`, etc.).
"""
abstract type AbstractSellkeAlgorithm <: SciMLBase.AbstractSciMLAlgorithm end

"""
    SellkeRTC()

Reference reaction-level Random Time Change (Anderson MNRM) algorithm using
residual exponential budgets `B_j = P_j - A_j` for the supported autonomous
pure-jump Markov subset.
"""
struct SellkeRTC <: AbstractSellkeAlgorithm end

"""
    InjectedRTCTape(residuals::Vector{Vector{Float64}})

Deterministic residual budget tape for exact hand-worked trace verification.
`residuals[j][k]` supplies the `k`-th unit-exponential budget for reaction `j`.
"""
struct InjectedRTCTape
    residuals::Vector{Vector{Float64}}
end

function _next_exp(tape::InjectedRTCTape, ch::Int, firing_idx::Int)
    vec = tape.residuals[ch]
    if firing_idx > length(vec)
        error("InjectedRTCTape exhausted for channel $ch at draw #$firing_idx.")
    end
    val = vec[firing_idx]
    val >= 0.0 || error("InjectedRTCTape residual must be non-negative; got $val.")
    return val
end

"""
    KeyedRTCStream(seed::UInt64, replicate::UInt64 = UInt64(1))

Deterministic per-(channel, firing_index) unit-exponential generator using SplitMix64
key mixing (zero dependence on Julia's process-dependent `hash`, thread assignment,
`saveat`, or event ordering across channels). Replaced/extended by Philox4x64 in M2.
"""
struct KeyedRTCStream
    seed::UInt64
    replicate::UInt64
end

KeyedRTCStream(seed::Integer, replicate::Integer = 1) =
    KeyedRTCStream(seed % UInt64, replicate % UInt64)

@inline function _splitmix64(x::UInt64)
    z = x + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

@inline function _next_exp(stream::KeyedRTCStream, ch::Int, firing_idx::Int)
    # Mix (seed, replicate, channel, firing_idx) cleanly without collision-prone truncation
    h = _splitmix64(stream.seed)
    h = _splitmix64(h ⊻ stream.replicate)
    h = _splitmix64(h ⊻ UInt64(ch))
    w = _splitmix64(h ⊻ UInt64(firing_idx))
    u = uniform53(w)
    return -log1p(-u)
end

@inline function _next_exp(rng::Random.AbstractRNG, ::Int, ::Int)
    return Random.randexp(rng)
end

@inline function _next_exp(noise::AbstractSellkeNoise, ch::Int, firing_idx::Int)
    return draw_exp(noise, LANE_CHANNEL, ch, 0, firing_idx)
end

"""
    EventLedger

Recorded jump event history `(times, reaction_ids)` plus optional individual sojourn
metadata (`entity_ids`, `enter_times`, `initial_ages`, `censored_sojourns`) populated by
`SellkeIndividual` and `SellkeHybrid` when `save_events = true` for exact non-Markovian
path log-likelihood evaluation (`loglikelihood_sellke_path`).
"""
struct EventLedger
    times::Vector{Float64}
    reaction_ids::Vector{Int}
    entity_ids::Vector{UInt64}
    enter_times::Vector{Float64}
    initial_ages::Vector{Float64}
    censored_sojourns::Vector{Tuple{Int, Float64, Float64}} # (src_u, effective_enter_time, initial_age)
end

EventLedger(times::Vector{Float64}, reaction_ids::Vector{Int}) =
    EventLedger(times, reaction_ids, UInt64[], Float64[], Float64[], Tuple{Int, Float64, Float64}[])

"""
    RTCSolution

Right-continuous trajectory solution returned by `simulate_rtc`.
Supports species indexing (`sol[:S]`) and piecewise-constant evaluation (`sol(t)`).
"""
struct RTCSolution
    t::Vector{Float64}
    u::Vector{Vector{Int}}
    species_names::Vector{Symbol}
    retcode::Symbol
    events::Union{Nothing, EventLedger}
    final_residuals::Vector{Float64}
    n_events::Int
    report::CompilationReport
end

function Base.getindex(sol::RTCSolution, name::Symbol)
    idx = findfirst(==(name), sol.species_names)
    idx === nothing && throw(KeyError(name))
    return [state[idx] for state in sol.u]
end

"""
Right-continuous piecewise-constant interpolation `sol(t_query)`.
"""
function (sol::RTCSolution)(t_query::Real)
    isempty(sol.t) && error("Empty RTCSolution.")
    tq = Float64(t_query)
    isnan(tq) && throw(DomainError(tq, "Query time must not be NaN."))
    tq == 0.0 && (tq = 0.0)
    if tq < sol.t[1]
        throw(DomainError(tq, "Query time $tq precedes simulation start $(sol.t[1])."))
    end
    idx = max(1, searchsortedlast(sol.t, tq))
    return copy(sol.u[idx])
end

"""
    simulate_rtc(rn::ReactionSystem, u0map, tspan, pmap;
                 seed = 1,
                 replicate = 1,
                 tape = nothing,
                 rng = nothing,
                 saveat = nothing,
                 save_events::Bool = false,
                 maxevents::Int = 10_000_000,
                 equivalence::Symbol = :counts) -> RTCSolution

Exact reaction-level Random Time Change (Anderson MNRM) reference simulator on the
supported autonomous pure-jump Markov subset (ADR-002).

- Maintains residual exponential budgets `B_j = P_j - A_j` directly.
- Disabled channels (`rate == 0`) retain their residuals without resampling.
- `saveat` and `save_events` never perturb the random stream.
- Hitting `maxevents` returns `retcode = :MaxIters` with the last valid state.
"""
function simulate_rtc(rn::ReactionSystem, u0map, tspan::Tuple{<:Real, <:Real}, pmap;
                      seed::Integer = 1,
                      replicate::Integer = 1,
                      tape = nothing,
                      rng::Union{Nothing, Random.AbstractRNG} = nothing,
                      saveat = nothing,
                      save_events::Bool = false,
                      maxevents::Int = 10_000_000,
                      equivalence::Symbol = :counts)
    adapted = adapt_reaction_system(rn)
    sc = classify_structure(adapted)
    report = classify_params(sc, pmap; equivalence = equivalence)
    return simulate_rtc(report, u0map, tspan;
                        seed = seed, replicate = replicate, tape = tape, rng = rng,
                        saveat = saveat, save_events = save_events, maxevents = maxevents)
end

function _rtc_inner_loop!(cp::CompiledPropensities{F},
                          source::S,
                          adapted::AdaptedSystem,
                          u::Vector{Int},
                          rates::Vector{Float64},
                          residuals::Vector{Float64},
                          firing_idx::Vector{Int},
                          ts::Vector{Float64},
                          us::Vector{Vector{Int}},
                          save_grid::Union{Nothing, Vector{Float64}},
                          save_cursor::Int,
                          save_events::Bool,
                          ev_times::Union{Nothing, Vector{Float64}},
                          ev_rxs::Union{Nothing, Vector{Int}},
                          t0::Float64,
                          t_end::Float64,
                          maxevents::Int) where {F, S}
    n_rx = length(adapted.reactions)
    t = t0
    n_events = 0
    retcode = :Success
    const_tol = 1e-12
    rxs = adapted.reactions
    u_f = Vector{Float64}(undef, length(u))

    while t <= t_end
        @inbounds for i in eachindex(u)
            u_f[i] = Float64(u[i])
        end
        cp.eval!(rates, u_f, t)

        # Validate finite non-negative rates & find earliest firing channel
        dt_min = Inf
        j_star = 0
        @inbounds for j in 1:n_rx
            rx_j = rxs[j]
            enabled_j = true
            for (si, st) in rx_j.substrates
                if u[si] < st
                    enabled_j = false
                    break
                end
            end
            if !enabled_j
                rates[j] = 0.0
                continue
            end
            rj = rates[j]
            if !isfinite(rj) || rj < -const_tol
                error("Invalid propensity $rj for reaction #$(j) (`$(rxs[j].id)`) at t=$t, u=$u.")
            end
            if rj < 0.0
                rj = 0.0
                rates[j] = 0.0
            end
            if rj > 0.0
                dt_j = residuals[j] / rj
                if dt_j < dt_min
                    dt_min = dt_j
                    j_star = j
                end
            end
        end

        # R26-L12: Handle overflowing signed-interval spans (e.g. (-1e308, 1e308)) or waiting times in BigFloat
        dt_rem_f64 = t_end - t
        need_bf_rtc = !isfinite(dt_rem_f64) ||
                      (j_star == 0 && any(j -> rates[j] > 0.0 && isfinite(residuals[j]), 1:n_rx)) ||
                      (j_star != 0 && !isfinite(dt_min))
        if need_bf_rtc && isfinite(t_end)
            bf_res = setprecision(BigFloat, 128) do
                t_bf = BigFloat(t)
                tend_bf = BigFloat(t_end)
                dt_rem_bf = tend_bf - t_bf
                dt_min_bf = BigFloat(Inf)
                j_bf = 0
                for j in 1:n_rx
                    rj = rates[j]
                    if rj > 0.0 && isfinite(residuals[j])
                        dtj_bf = BigFloat(residuals[j]) / BigFloat(rj)
                        if dtj_bf < dt_min_bf
                            dt_min_bf = dtj_bf
                            j_bf = j
                        end
                    end
                end
                if j_bf == 0 || dt_min_bf > dt_rem_bf
                    new_res = Vector{Float64}(undef, n_rx)
                    for j in 1:n_rx
                        rj = rates[j]
                        if rj > 0.0 && dt_rem_bf > 0
                            rv = BigFloat(residuals[j]) - BigFloat(rj) * dt_rem_bf
                            rv_f = Float64(rv)
                            if rv_f < 0.0
                                tol_j = max(const_tol, 64.0 * eps(max(abs(residuals[j]), 1.0)))
                                rv_f >= -tol_j || error("Negative residual $rv_f at horizon for channel $j.")
                                rv_f = 0.0
                            end
                            new_res[j] = rv_f
                        else
                            new_res[j] = residuals[j]
                        end
                    end
                    return (true, 0, t_end, new_res)
                else
                    t_nxt_f = Float64(t_bf + dt_min_bf)
                    new_res = Vector{Float64}(undef, n_rx)
                    for j in 1:n_rx
                        if j == j_bf
                            new_res[j] = 0.0
                        elseif rates[j] > 0.0
                            rv_f = Float64(BigFloat(residuals[j]) - BigFloat(rates[j]) * dt_min_bf)
                            new_res[j] = rv_f > 0.0 ? rv_f : 0.0
                        else
                            new_res[j] = residuals[j]
                        end
                    end
                    return (false, j_bf, t_nxt_f, new_res)
                end
            end
            at_horizon_bf, j_bf, t_next_bf, res_bf = bf_res
            if at_horizon_bf
                copyto!(residuals, res_bf)
                if save_grid !== nothing
                    while save_cursor <= length(save_grid)
                        push!(ts, save_grid[save_cursor])
                        push!(us, copy(u))
                        save_cursor += 1
                    end
                elseif ts[end] < t_end
                    push!(ts, t_end)
                    push!(us, copy(u))
                end
                t = t_end
                break
            end
            j_star = j_bf
            t_next = t_next_bf
            if n_events >= maxevents
                if save_grid !== nothing
                    while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t
                        push!(ts, save_grid[save_cursor])
                        push!(us, copy(u))
                        save_cursor += 1
                    end
                    if isempty(ts) || ts[end] < t
                        push!(ts, t)
                        push!(us, copy(u))
                    end
                end
                retcode = :MaxIters
                break
            end
            if save_grid !== nothing
                while save_cursor <= length(save_grid) && save_grid[save_cursor] < t_next
                    push!(ts, save_grid[save_cursor])
                    push!(us, copy(u))
                    save_cursor += 1
                end
            end
            copyto!(residuals, res_bf)
            t = t_next
            rx = @inbounds rxs[j_star]
            @inbounds for (si, st) in rx.substrates
                if u[si] < st
                    error("Feasibility violation: reaction #$(j_star) (`$(rx.id)`) fired with u[$si]=$(u[si]) < $st at t=$t.")
                end
            end
            _checked_apply_net!(u, rx.net)
            n_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t)
                push!(ev_rxs::Vector{Int}, j_star)
            end
            @inbounds begin
                firing_idx[j_star] += 1
                residuals[j_star] = _next_exp(source, j_star, firing_idx[j_star])
            end
            if save_grid === nothing
                push!(ts, t)
                push!(us, copy(u))
            end
            continue
        end

        # Horizon or absorbing state reached
        if j_star == 0 || t + dt_min > t_end
            dt_rem = t_end - t
            if dt_rem > 0.0
                @inbounds for j in 1:n_rx
                    rj = rates[j]
                    if rj > 0.0
                        res_prev = residuals[j]
                        residuals[j] = res_prev - rj * dt_rem
                        if residuals[j] < 0.0
                            tol_j = max(const_tol, 64.0 * eps(max(abs(res_prev), abs(rj * dt_rem), 1.0)))
                            residuals[j] >= -tol_j || error("Negative residual $(residuals[j]) at horizon for channel $j.")
                            residuals[j] = 0.0
                        end
                    end
                end
            end
            if save_grid !== nothing
                while save_cursor <= length(save_grid)
                    push!(ts, save_grid[save_cursor])
                    push!(us, copy(u))
                    save_cursor += 1
                end
            else
                if ts[end] < t_end
                    push!(ts, t_end)
                    push!(us, copy(u))
                end
            end
            t = t_end
            break
        end

        t_next = t + dt_min

        if n_events >= maxevents
            if save_grid !== nothing
                while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t
                    push!(ts, save_grid[save_cursor])
                    push!(us, copy(u))
                    save_cursor += 1
                end
                if isempty(ts) || ts[end] < t
                    push!(ts, t)
                    push!(us, copy(u))
                end
            end
            retcode = :MaxIters
            break
        end

        # Flush saveat points strictly before t_next (right-continuous state after all tied jumps at `t`)
        if save_grid !== nothing
            while save_cursor <= length(save_grid) && save_grid[save_cursor] < t_next
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        end

        # Advance all residuals using PRE-event rates (disabled channels retain residuals)
        @inbounds for j in 1:n_rx
            rj = rates[j]
            if rj > 0.0
                if j == j_star
                    residuals[j] = 0.0
                else
                    res_prev = residuals[j]
                    residuals[j] = res_prev - rj * dt_min
                    if residuals[j] < 0.0
                        tol_j = max(const_tol, 64.0 * eps(max(abs(res_prev), abs(rj * dt_min), 1.0)))
                        residuals[j] >= -tol_j || error("Negative residual $(residuals[j]) for channel $j at t=$t_next.")
                        residuals[j] = 0.0
                    end
                end
            end
        end

        t = t_next

        # Validate substrate feasibility before atomic update
        rx = @inbounds rxs[j_star]
        @inbounds for (si, st) in rx.substrates
            if u[si] < st
                error("Feasibility violation: reaction #$(j_star) (`$(rx.id)`) fired with u[$si]=$(u[si]) < $st at t=$t.")
            end
        end

        # Atomic net stoichiometry update (checked against Int overflow)
        _checked_apply_net!(u, rx.net)

        n_events += 1
        if save_events
            push!(ev_times::Vector{Float64}, t)
            push!(ev_rxs::Vector{Int}, j_star)
        end

        # Draw fresh residual for fired channel only
        @inbounds begin
            firing_idx[j_star] += 1
            residuals[j_star] = _next_exp(source, j_star, firing_idx[j_star])
        end

        # Record post-jump right-continuous state
        if save_grid === nothing
            push!(ts, t)
            push!(us, copy(u))
        end
    end

    return retcode, n_events
end

function _build_save_grid(saveat, t0::Float64, t_end::Float64)::Union{Nothing, Vector{Float64}}
    saveat === nothing && return nothing
    if saveat isa Real
        step = Float64(saveat)
        (isfinite(step) && step > 0.0) ||
            throw(ArgumentError("Scalar `saveat` must be finite and > 0; got $saveat."))
        isfinite(t_end) ||
            throw(ArgumentError("Scalar `saveat = $saveat` requires a finite `tspan[2]` (got $t_end)."))
        return collect(t0:step:t_end)
    else
        grid = sort!(Float64[Float64(x) for x in saveat])
        filter!(x -> t0 <= x <= t_end, grid)
        return grid
    end
end

function simulate_rtc(report::CompilationReport, u0map, tspan::Tuple{<:Real, <:Real};
                      seed::Integer = 1,
                      replicate::Integer = 1,
                      tape = nothing,
                      rng::Union{Nothing, Random.AbstractRNG} = nothing,
                      saveat = nothing,
                      save_events::Bool = false,
                      maxevents::Int = 10_000_000,
                      check_embedded_interventions::Bool = true)
    adapted = report.structural.adapted
    if _get_cached_has_nonexp(report)
        throw(ArgumentError("SellkeRTC supports pure-jump Markov networks only and never silently runs non-exponential Sellke dwell metadata on a Markovian surrogate (ADR-002). Use SellkeIndividual() or SellkeFinalSize() instead."))
    end
    if _has_infectivity_kernels(adapted)
        throw(ArgumentError("SellkeRTC does not support age-of-infection `@infectivity` kernels; use `SellkeHybrid()` or `SellkeDiscrete()`."))
    end
    if _has_susceptibility_kernels(adapted)
        throw(ArgumentError("SellkeRTC does not support continuous `@susceptibility` waning kernels; use `SellkeWaning()`."))
    end
    meta = adapted.system_metadata
    if meta !== nothing && meta.flow_spec !== nothing
        throw(ArgumentError("SellkeRTC does not support declarative `@flow` continuous ODEs; use `SellkeHybrid()`."))
    end
    if check_embedded_interventions && meta !== nothing && meta.interventions !== nothing
        throw(ArgumentError("SellkeRTC does not support embedded `@interventions`; use `SellkeHybrid()` via `SellkeProblem`."))
    end
    sus_dists, inf_dists = _get_cached_het_dists(report)
    if any(!isnothing, sus_dists) || any(!isnothing, inf_dists)
        throw(ArgumentError("SellkeRTC does not support individual `[susceptibility]` or `[infectivity]` heterogeneity; use `SellkeIndividual()`, `SellkeHybrid()`, or `SellkeDiscrete()`."))
    end
    if !adapted.is_autonomous || any(rx -> rx.time_dependent, adapted.reactions)
        throw(ArgumentError("SellkeRTC supports autonomous pure-jump Markov networks only; use `SellkeHybrid()` for time-dependent hazards."))
    end
    if report.level == :unsupported
        throw(ArgumentError("Cannot simulate unsupported model under contract `:$(report.equivalence)`: $(join(report.reasons, "; "))"))
    end

    t0 = Float64(tspan[1])
    t_end = Float64(tspan[2])
    (isfinite(t0) && isfinite(t_end) && t_end >= t0) ||
        throw(ArgumentError("Invalid tspan ($t0, $t_end): requires finite t_end >= t0."))

    u = u0map isa AbstractVector{<:Integer} ? Int.(u0map) : resolve_u0(adapted, u0map)
    length(u) == length(adapted.species) ||
        throw(ArgumentError("u0 length $(length(u)) does not match $(length(adapted.species)) species."))
    all(>=(0), u) || throw(ArgumentError("Initial species counts must be non-negative integers."))

    # Check N != sum(u0) warning on closed models (ADR-001 / Pitfall #1)
    if !isempty(adapted.conservation_laws)
        n_idx = findfirst(==(:N), adapted.parameter_names)
        if n_idx !== nothing
            N_val = report.param_values[adapted.parameters[n_idx]]
            if isfinite(N_val) && isapprox(N_val, round(N_val)) && round(N_val) != Float64(sum(u))
                @warn "Parameter `N` ($N_val) does not match sum(u0) ($(sum(u))) on a model with conservation laws."
            end
        end
    end

    cp = _get_cached_propensities(report)
    n_rx = length(adapted.reactions)
    rates = Vector{Float64}(undef, n_rx)
    residuals = Vector{Float64}(undef, n_rx)
    firing_idx = ones(Int, n_rx)

    source = tape !== nothing ? tape :
             rng  !== nothing ? rng  :
             KeyedRTCStream(seed, replicate)

    for j in 1:n_rx
        residuals[j] = _next_exp(source, j, 1)
    end

    # Prepare saveat schedule (if requested)
    save_grid = _build_save_grid(saveat, t0, t_end)
    save_cursor = 1

    ts = Float64[]
    us = Vector{Vector{Int}}()
    if save_grid === nothing
        push!(ts, t0)
        push!(us, copy(u))
    end

    ev_times = save_events ? Float64[] : nothing
    ev_rxs   = save_events ? Int[]     : nothing

    retcode, n_events = _rtc_inner_loop!(cp, source, adapted, u, rates, residuals, firing_idx,
                                         ts, us, save_grid, save_cursor, save_events,
                                         ev_times, ev_rxs, t0, t_end, maxevents)

    ledger = save_events ? EventLedger(ev_times, ev_rxs) : nothing
    return RTCSolution(ts, us, adapted.species_names, retcode, ledger, residuals, n_events, report)
end
