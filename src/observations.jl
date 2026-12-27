# ===========================================================================
# Declarative Observation Models (Surveillance, Delays & AD-Safe Log-Likelihood)
# ===========================================================================
#
# Decouples the latent stochastic epidemic trajectory (`SellkeSolution`) from noisy,
# under-reported, overdispersed, delayed, or survey-sampled epidemic observations.
# All `observation_loglikelihood` routines are written in generic `Real` arithmetic
# via `SpecialFunctions.loggamma`, making them directly differentiable with
# `ForwardDiff.jl` over reporting/dispersion parameters.

"""
    AbstractObservationModel

Abstract supertype for declarative epidemic observation models in `Sellke.jl`.
"""
abstract type AbstractObservationModel end

"""
    BinomialReporting(ρ)

Each true case (in an interval) is independently reported with probability `ρ ∈ [0, 1]`:
`Y_k ~ Binomial(Δ_k, ρ)`.
"""
struct BinomialReporting{T <: Real} <: AbstractObservationModel
    ρ::T
    function BinomialReporting(ρ::T) where {T <: Real}
        (isfinite(_primal_f64(ρ)) && 0.0 <= _primal_f64(ρ) <= 1.0) ||
            throw(DomainError(ρ, "BinomialReporting requires ρ ∈ [0, 1]; got $ρ."))
        return new{T}(ρ)
    end
end

"""
    PoissonReporting(ρ; background = 0.0)

Observed counts follow `Y_k ~ Poisson(ρ * signal_k + background)` with `ρ >= 0`
and `background >= 0`.
"""
struct PoissonReporting{T1 <: Real, T2 <: Real} <: AbstractObservationModel
    ρ::T1
    background::T2
    function PoissonReporting(ρ::T1; background::T2 = 0.0) where {T1 <: Real, T2 <: Real}
        (isfinite(_primal_f64(ρ)) && _primal_f64(ρ) >= 0.0) || throw(DomainError(ρ, "PoissonReporting requires finite ρ >= 0; got $ρ."))
        (isfinite(_primal_f64(background)) && _primal_f64(background) >= 0.0) || throw(DomainError(background, "PoissonReporting requires finite background >= 0; got $background."))
        return new{T1, T2}(ρ, background)
    end
end

"""
    NegativeBinomialReporting(ρ, ϕ; background = 0.0)

Overdispersed case reporting in mean-dispersion parameterization (`neg_binomial_2`):
`μ_k = ρ * signal_k + background`, `Var(Y_k) = μ_k + μ_k^2 / ϕ` (`ρ >= 0`, `ϕ > 0`,
`background >= 0`). Converges to `PoissonReporting(ρ; background)` as `ϕ -> ∞`.
"""
struct NegativeBinomialReporting{T1 <: Real, T2 <: Real, T3 <: Real} <: AbstractObservationModel
    ρ::T1
    ϕ::T2
    background::T3
    function NegativeBinomialReporting(ρ::T1, ϕ::T2; background::T3 = 0.0) where {T1 <: Real, T2 <: Real, T3 <: Real}
        (isfinite(_primal_f64(ρ)) && _primal_f64(ρ) >= 0.0) || throw(DomainError(ρ, "NegativeBinomialReporting requires finite ρ >= 0; got $ρ."))
        (isfinite(_primal_f64(ϕ)) && _primal_f64(ϕ) > 0.0) || throw(DomainError(ϕ, "NegativeBinomialReporting requires finite dispersion ϕ > 0; got $ϕ."))
        (isfinite(_primal_f64(background)) && _primal_f64(background) >= 0.0) || throw(DomainError(background, "NegativeBinomialReporting requires finite background >= 0; got $background."))
        return new{T1, T2, T3}(ρ, ϕ, background)
    end
end

"""
    PrevalenceSurvey(n_tested; species = :I, total_species = nothing,
                     sensitivity = 1.0, specificity = 1.0)

Cross-sectional diagnostic survey testing `n_tested` individuals at each time `t_k`.
If true prevalence is `p_k = u[species](t_k) / N(t_k)`, observed test positives follow
`Y_k ~ Binomial(n_tested, se * p_k + (1 - sp) * (1 - p_k))`.
"""
struct PrevalenceSurvey{N <: Union{Int, Vector{Int}}, T1 <: Real, T2 <: Real} <: AbstractObservationModel
    n_tested::N
    species::Symbol
    total_species::Union{Nothing, Vector{Symbol}}
    sensitivity::T1
    specificity::T2
    function PrevalenceSurvey(n_tested::Integer;
                              species::Symbol = :I,
                              total_species::Union{Nothing, AbstractVector{Symbol}} = nothing,
                              sensitivity::T1 = 1.0,
                              specificity::T2 = 1.0) where {T1 <: Real, T2 <: Real}
        nt = Int(n_tested)
        nt >= 0 || throw(DomainError(nt, "PrevalenceSurvey requires n_tested >= 0; got $n_tested."))
        (isfinite(_primal_f64(sensitivity)) && 0.0 <= _primal_f64(sensitivity) <= 1.0) ||
            throw(DomainError(sensitivity, "PrevalenceSurvey requires sensitivity ∈ [0, 1]; got $sensitivity."))
        (isfinite(_primal_f64(specificity)) && 0.0 <= _primal_f64(specificity) <= 1.0) ||
            throw(DomainError(specificity, "PrevalenceSurvey requires specificity ∈ [0, 1]; got $specificity."))
        ts_vec = total_species === nothing ? nothing : collect(Symbol, total_species)
        return new{Int, T1, T2}(nt, species, ts_vec, sensitivity, specificity)
    end
    function PrevalenceSurvey(n_tested::AbstractVector{<:Integer};
                              species::Symbol = :I,
                              total_species::Union{Nothing, AbstractVector{Symbol}} = nothing,
                              sensitivity::T1 = 1.0,
                              specificity::T2 = 1.0) where {T1 <: Real, T2 <: Real}
        nt_vec = Int[Int(x) for x in n_tested]
        all(>=(0), nt_vec) || throw(DomainError(nt_vec, "PrevalenceSurvey requires all n_tested >= 0."))
        (isfinite(_primal_f64(sensitivity)) && 0.0 <= _primal_f64(sensitivity) <= 1.0) ||
            throw(DomainError(sensitivity, "PrevalenceSurvey requires sensitivity ∈ [0, 1]; got $sensitivity."))
        (isfinite(_primal_f64(specificity)) && 0.0 <= _primal_f64(specificity) <= 1.0) ||
            throw(DomainError(specificity, "PrevalenceSurvey requires specificity ∈ [0, 1]; got $specificity."))
        ts_vec = total_species === nothing ? nothing : collect(Symbol, total_species)
        return new{Vector{Int}, T1, T2}(nt_vec, species, ts_vec, sensitivity, specificity)
    end
end

function _full_discrete_convolve(w1::AbstractVector, w2::AbstractVector)
    T = promote_type(eltype(w1), eltype(w2), Float64)
    out = zeros(T, length(w1) + length(w2) - 1)
    @inbounds for i in eachindex(w1), j in eachindex(w2)
        out[i + j - 1] += w1[i] * w2[j]
    end
    return out
end

"""
    DelayedReporting(base::Union{PoissonReporting, NegativeBinomialReporting, DelayedReporting},
                     delay_weights::AbstractVector{<:Real})

Convolves true interval incidence with discrete reporting-lag weights `delay_weights`
(lag `0, 1, ..., L`; automatically normalized to sum to 1) before applying `base`
(Poisson or NegativeBinomial reporting, where deterministic rate convolution matches
both `observe` and `observation_loglikelihood` identically). Nested `DelayedReporting`
layers are automatically flattened by discrete convolution.
"""
struct DelayedReporting{B <: Union{PoissonReporting, NegativeBinomialReporting}, W <: Real} <: AbstractObservationModel
    base::B
    delay_weights::Vector{W}
    function DelayedReporting(base::AbstractObservationModel, delay_weights::AbstractVector{W}) where {W <: Real}
        if !(base isa PoissonReporting || base isa NegativeBinomialReporting || base isa DelayedReporting)
            throw(ArgumentError("DelayedReporting requires a `PoissonReporting` or `NegativeBinomialReporting` base (got `$(typeof(base))`): `BinomialReporting` / `PrevalenceSurvey` with reporting lags do not factor into an exact convolution likelihood."))
        end
        isempty(delay_weights) && throw(ArgumentError("DelayedReporting requires non-empty `delay_weights`."))
        all(w -> isfinite(_primal_f64(w)) && _primal_f64(w) >= 0.0, delay_weights) ||
            throw(DomainError(delay_weights, "DelayedReporting weights must be finite and non-negative."))
        m = maximum(_primal_f64, delay_weights)
        m > 0.0 || throw(DomainError(m, "DelayedReporting weights must have positive sum."))
        scaled = [w / m for w in delay_weights]
        s = sum(scaled)
        wn = [w / s for w in scaled]
        if base isa DelayedReporting
            w_comb = _full_discrete_convolve(base.delay_weights, wn)
            return new{typeof(base.base), eltype(w_comb)}(base.base, w_comb)
        end
        return new{typeof(base), eltype(wn)}(base, wn)
    end
end

# ---------------------------------------------------------------------------
# Signal Extraction from SellkeSolution
# ---------------------------------------------------------------------------

function _has_solution_state_pulses(sol::SellkeSolution)::Bool
    return any(iv -> !isempty(iv.state_pulses), _solution_interventions(sol))
end

function _eval_solution_states_exact(sol::SellkeSolution, ts::Vector{Float64})::Vector{Vector{Int}}
    if sol.retcode !== SciMLBase.ReturnCode.Success
        throw(ArgumentError("Cannot extract observations from an incomplete `SellkeSolution` (retcode = $(sol.retcode)); increase `maxevents` or fix the trajectory."))
    end
    if sol.observation_mode === :full_events
        return Vector{Int}[sol(tk) for tk in ts]
    end
    # On :sampled (saveat) trajectories, check whether every requested time lies on sol.t.
    # Bound match tolerance by 0.25 of the adjacent grid gap so large calendar origins
    # (e.g. t = 1e12, dt = 1.0) never snap across grid spacing.
    t_saved = sol.t
    n_saved = length(t_saved)
    matched_idx = Vector{Int}(undef, length(ts))
    has_replay = sol.events !== nothing && !_has_solution_state_pulses(sol)
    all_on_grid = true
    for (qi, tk) in enumerate(ts)
        idx = searchsortedlast(t_saved, tk)
        d_l = idx >= 1 ? abs(t_saved[idx] - tk) : Inf
        d_r = (idx + 1) <= n_saved ? abs(t_saved[idx + 1] - tk) : Inf
        if has_replay
            if d_l == 0.0
                matched_idx[qi] = idx
            elseif d_r == 0.0
                matched_idx[qi] = idx + 1
            else
                all_on_grid = false
                break
            end
            continue
        end
        tol_base = max(1e-12, 8.0 * eps(max(1.0, abs(tk))))
        tol_l = if idx >= 1
            gap = Inf
            if idx + 1 <= n_saved
                gap = min(gap, t_saved[idx + 1] - t_saved[idx])
            end
            if idx - 1 >= 1
                gap = min(gap, t_saved[idx] - t_saved[idx - 1])
            end
            isfinite(gap) ? min(tol_base, 0.25 * gap) : tol_base
        else
            0.0
        end
        tol_r = if (idx + 1) <= n_saved
            gap = Inf
            if idx >= 1
                gap = min(gap, t_saved[idx + 1] - t_saved[idx])
            end
            if idx + 2 <= n_saved
                gap = min(gap, t_saved[idx + 2] - t_saved[idx + 1])
            end
            isfinite(gap) ? min(tol_base, 0.25 * gap) : tol_base
        else
            0.0
        end
        on_l = idx >= 1 && d_l <= tol_l
        on_r = (idx + 1) <= n_saved && d_r <= tol_r
        if on_l && on_r
            matched_idx[qi] = d_r < d_l ? (idx + 1) : idx
        elseif on_l
            matched_idx[qi] = idx
        elseif on_r
            matched_idx[qi] = idx + 1
        else
            all_on_grid = false
            break
        end
    end
    if all_on_grid
        return Vector{Int}[copy(sol.u[i]) for i in matched_idx]
    end
    # Off-grid query on a :sampled trajectory: replay exact event ledger when available and pulse-free
    if sol.events !== nothing && !_has_solution_state_pulses(sol)
        ad = sol.report.structural.adapted
        evs = sol.events
        u_cur = copy(sol.prob.u0)
        n_ev = length(evs.times)
        ev_k = 1
        out = Vector{Vector{Int}}(undef, length(ts))
        perm = sortperm(ts)
        t_start = sol.prob.tspan[1]
        t_end = sol.prob.tspan[2]
        for idx_q in perm
            tk = ts[idx_q]
            if tk < t_start - 1e-12
                throw(DomainError(tk, "Query time $tk precedes simulation start $t_start."))
            end
            if isfinite(t_end) && tk > t_end + 1e-12
                throw(DomainError(tk, "Query time $tk exceeds simulation horizon $t_end."))
            end
            while ev_k <= n_ev && evs.times[ev_k] <= tk
                for (si, dn) in ad.reactions[evs.reaction_ids[ev_k]].net
                    u_cur[si] += dn
                end
                ev_k += 1
            end
            out[idx_q] = copy(u_cur)
        end
        return out
    end
    throw(ArgumentError("Cannot evaluate species counts at off-grid observation time(s) on a `saveat`-coarsened `SellkeSolution` without a pulse-free event ledger; simulate with `saveat = nothing`, include all observation `times` in `saveat`, or pass `save_events = true`."))
end

function _extract_signal_from_solution(sol::SellkeSolution,
                                       times::AbstractVector{<:Real};
                                       species = nothing,
                                       mode::Symbol = :incidence,
                                       direction::Symbol = :auto)::Vector{Float64}
    (mode === :incidence || mode === :prevalence) ||
        throw(ArgumentError("Unsupported observation `mode = :$mode`; expected `:incidence` or `:prevalence`."))
    (direction === :auto || direction === :accumulation || direction === :depletion) ||
        throw(ArgumentError("Unsupported observation `direction = :$direction`; expected `:auto`, `:accumulation`, or `:depletion`."))

    ts = Float64[Float64(t) for t in times]
    issorted(ts) || throw(ArgumentError("Observation `times` must be sorted in ascending order."))

    sc = sol.report.structural
    ad = sc.adapted

    # Reaction-pair event counting when `species = (:S => :I)` and `sol.events !== nothing`
    if species isa Pair
        if sol.retcode !== SciMLBase.ReturnCode.Success
            throw(ArgumentError("Cannot extract observations from an incomplete `SellkeSolution` (retcode = $(sol.retcode)); increase `maxevents` or fix the trajectory."))
        end
        mode === :incidence || throw(ArgumentError("Reaction-pair `species = $species` requires `mode = :incidence`."))
        length(ts) >= 2 || throw(ArgumentError("Incidence mode requires at least 2 time points (bin edges)."))
        sol.events === nothing &&
            throw(ArgumentError("Counting reaction-pair `$species` requires `save_events = true` when solving."))
        src_sym, dst_sym = species
        matching_rxs = Set{Int}()
        for (r_idx, _) in enumerate(ad.reactions)
            s_i = sc.reaction_sources[r_idx]
            d_i = sc.reaction_dests[r_idx]
            s_nm = s_i === nothing ? nothing : ad.species_names[s_i]
            d_nm = d_i === nothing ? nothing : ad.species_names[d_i]
            if s_nm === src_sym && d_nm === dst_sym
                push!(matching_rxs, r_idx)
            end
        end
        isempty(matching_rxs) && throw(ArgumentError("No reaction matching `$species` found in system."))
        t_start = sol.prob.tspan[1]
        t_end = sol.prob.tspan[2]
        tol_lo = max(1e-12, 8.0 * eps(max(1.0, abs(t_start))))
        if ts[1] < t_start - tol_lo
            throw(DomainError(ts[1], "Observation time $(ts[1]) precedes simulation start $t_start."))
        end
        if isfinite(t_end)
            tol_hi = max(1e-12, 8.0 * eps(max(1.0, abs(t_end))))
            if ts[end] > t_end + tol_hi
                throw(DomainError(ts[end], "Observation time $(ts[end]) exceeds simulation horizon $t_end."))
            end
        end
        counts = zeros(Float64, length(ts) - 1)
        evs = sol.events
        for k in eachindex(evs.times)
            (evs.reaction_ids[k] in matching_rxs) || continue
            tk = evs.times[k]
            (tk <= ts[1] || tk > ts[end]) && continue
            bin = searchsortedfirst(ts, tk) - 1
            bin = clamp(bin, 1, length(counts))
            counts[bin] += 1.0
        end
        return counts
    end

    # Resolve target species symbol & direction
    sp_sym = if species !== nothing
        species isa Symbol ? species : _species_symbol(species)
    elseif mode === :prevalence
        # Default prevalence species: first non-absorbing autonomous species
        non_abs = Int[s for s in sc.autonomous if any(r -> sc.reaction_sources[r] == s, sol.report.active_reactions)]
        if !isempty(non_abs)
            ad.species_names[non_abs[1]]
        else
            throw(ArgumentError("Ambiguous default `:prevalence` species because the model has no non-absorbing autonomous compartment (e.g., all infectious exits are driven or time-dependent); pass `species = :...` explicitly."))
        end
    else
        # Default incidence species: first counter species if any, else sole driven compartment (depletion)
        if !isempty(sc.counter_indices)
            ad.species_names[sc.counter_indices[1]]
        elseif length(sc.driven) == 1
            s_idx = sc.driven[1]
            s_nm = ad.species_names[s_idx]
            has_inflow = any(rx -> any(p -> p[1] == s_idx && p[2] > 0, rx.net), ad.reactions)
            has_noninf_depletion = any(r -> any(p -> p[1] == s_idx && p[2] < 0, ad.reactions[r].net) &&
                                            !_is_driven_rx_infection(sc, ad, r), eachindex(ad.reactions))
            has_pulse_s = _interventions_touch_species(_solution_interventions(sol), s_nm)
            if has_inflow || has_noninf_depletion || has_pulse_s
                throw(ArgumentError("Ambiguous default `:incidence` depletion on `:$s_nm` because `:$s_nm` has inflows, state pulses, or competing non-infection exits; declare a monotonic counter species (`[sellke_species = :counter]` or `counter_species = [...]`), or pass `species = (:S => :I)` with `save_events = true`."))
            end
            s_nm
        else
            throw(ArgumentError("Ambiguous incidence species; pass `species = :...` explicitly."))
        end
    end

    sp_idx = findfirst(==(sp_sym), sol.species_names)
    sp_idx === nothing && throw(ArgumentError("Species `:$sp_sym` not found in SellkeSolution (available: $(sol.species_names))."))

    states = _eval_solution_states_exact(sol, ts)
    vals = Float64[Float64(st[sp_idx]) for st in states]
    if mode === :prevalence
        return vals
    end

    length(ts) >= 2 || throw(ArgumentError("Incidence mode requires at least 2 time points (bin edges)."))
    eff_dir = if direction !== :auto
        direction
    elseif sp_idx in sc.driven
        :depletion
    else
        :accumulation
    end

    out = Vector{Float64}(undef, length(ts) - 1)
    @inbounds for k in eachindex(out)
        diff = eff_dir === :depletion ? (vals[k] - vals[k + 1]) : (vals[k + 1] - vals[k])
        out[k] = max(0.0, diff)
    end
    return out
end

function _extract_prevalence_ratios(obs::PrevalenceSurvey, sol::SellkeSolution,
                                    times::AbstractVector{<:Real})::Vector{Float64}
    sc = sol.report.structural
    ad = sc.adapted
    sp_idx = findfirst(==(obs.species), sol.species_names)
    sp_idx === nothing && throw(ArgumentError("PrevalenceSurvey species `:$(obs.species)` not found in SellkeSolution."))
    counter_set = Set(sc.counter_indices)
    tot_idxs = if obs.total_species === nothing
        Int[i for i in eachindex(sol.species_names) if !(i in counter_set)]
    else
        Int[
            let ii = findfirst(==(s), sol.species_names)
                ii === nothing && throw(ArgumentError("PrevalenceSurvey total_species `:$s` not found."))
                ii
            end for s in obs.total_species
        ]
    end
    ts = Float64[Float64(tk) for tk in times]
    states = _eval_solution_states_exact(sol, ts)
    prev = Vector{Float64}(undef, length(ts))
    for k in eachindex(ts)
        st = states[k]
        denom = sum(st[i] for i in tot_idxs; init = 0)
        prev[k] = denom > 0 ? clamp(Float64(st[sp_idx]) / Float64(denom), 0.0, 1.0) : 0.0
    end
    return prev
end

"""
    observed_signal(sol::SellkeSolution, times::AbstractVector{<:Real};
                    species = nothing, mode = :incidence, direction = :auto) -> Vector{Float64}

Extract the latent incidence or prevalence signal vector from `sol` at `times` once,
for repeated likelihood evaluations `observation_loglikelihood(obs, signal, y_obs)`.
"""
function observed_signal(sol::SellkeSolution,
                         times::AbstractVector{<:Real};
                         species = nothing,
                         mode::Symbol = :incidence,
                         direction::Symbol = :auto)::Vector{Float64}
    return _extract_signal_from_solution(sol, times; species = species, mode = mode, direction = direction)
end

# ---------------------------------------------------------------------------
# AD-Safe Generic-Real Log-PMFs (SpecialFunctions.loggamma)
# ---------------------------------------------------------------------------

function _interventions_touch_species(ivs, s_nm::Symbol)::Bool
    ivs === nothing && return false
    if ivs isa InterventionProgram
        return any(a -> _interventions_touch_species(a, s_nm), ivs.atoms)
    elseif ivs isa InterventionAtom
        ivs.kind === :state || return false
        ivs.target === s_nm && return true
        if ivs.effect isa TransferEffect && ivs.effect.dest === s_nm
            return true
        end
        return false
    elseif ivs isa ScheduledIntervention
        return any(p -> p.source === s_nm || p.dest === s_nm, ivs.state_pulses)
    elseif ivs isa AbstractVector
        return any(x -> _interventions_touch_species(x, s_nm), ivs)
    end
    return false
end

@inline function _logpmf_binomial(y::Real, n::Real, p::Real; q = nothing)
    T = q === nothing ? promote_type(typeof(y), typeof(n), typeof(p), Float64) :
                        promote_type(typeof(y), typeof(n), typeof(p), typeof(q), Float64)
    yp = _primal_val(y)
    np = _primal_val(n)
    pp = _primal_val(p)
    qp = q === nothing ? (one(pp) - pp) : _primal_val(q)
    if !isfinite(yp) || !isinteger(yp) || !isfinite(np) || !isinteger(np) ||
       yp < 0 || np < 0 || yp > np || !(pp >= 0 && pp <= 1) || !(qp >= 0 && qp <= 1)
        return convert(T, -Inf)
    end
    yf, nf, pf = convert(T, y), convert(T, n), convert(T, p)
    qf = q === nothing ? (one(T) - pf) : convert(T, q)
    # R25-M33: Compute exact integer complement n - y before Float64 conversion (fixes n >= 2^53)
    ny_exact = (y isa Integer && n isa Integer) ? (n - y) : nothing
    nyf = ny_exact !== nothing ? convert(T, ny_exact) : (nf - yf)
    nyp = ny_exact !== nothing ? Float64(ny_exact) : _primal_val(nyf)
    @inline _log_q_val() = (q !== nothing && qp < 0.5) ? log(qf) : log1p(-pf)
    @inline _log_p_val() = (q !== nothing && qp < 0.5) ? log1p(-qf) : log(pf)
    if yp == 0
        if qp <= 0
            return np == 0 ? zero(T) : convert(T, -Inf)
        end
        return nf * _log_q_val()
    elseif nyp == 0
        if pp <= 0
            return convert(T, -Inf)
        end
        return nf * _log_p_val()
    end
    if pp <= 0 || qp <= 0
        return convert(T, -Inf)
    end
    if yp > 1024 && nyp > 1024
        δ = (q !== nothing && qp < 0.5) ? (nyf - nf * qf) : (nf * pf - yf)
        t1 = _primal_f64(δ) > -0.5 * yp ? yf * _l1mx(δ / yf) : (yf * (log(nf) + _log_p_val() - log(yf)) - δ)
        t2 = _primal_f64(-δ) > -0.5 * nyp ? nyf * _l1mx(-δ / nyf) : (nyf * (log(nf) + _log_q_val() - log(nyf)) + δ)
        dev = t1 + t2
        half_log = convert(T, 0.5) * (log(convert(T, 2π)) + log(yf) + log(nyf) - log(nf))
        return dev - half_log + _stirling_B(nf) - _stirling_B(yf) - _stirling_B(nyf)
    elseif _primal_f64(nf) > 1024.0 && min(yp, nyp) <= 1024.0
        # Exact cancellation-free log-binomial coefficient for large n with a small tail k = min(y, n-y)
        ki = Int(min(yp, nyp))
        log_bc = zero(T)
        for j in 0:(ki - 1)
            log_bc += log(nf - convert(T, j)) - log(convert(T, j + 1))
        end
        return log_bc + yf * _log_p_val() + nyf * _log_q_val()
    end
    return SpecialFunctions.loggamma(nf + one(T)) -
           SpecialFunctions.loggamma(yf + one(T)) -
           SpecialFunctions.loggamma(nyf + one(T)) +
           yf * _log_p_val() + nyf * _log_q_val()
end

@inline function _logpmf_poisson(y::Real, λ::Real)
    T = promote_type(typeof(y), typeof(λ), Float64)
    if !isfinite(y) || !isinteger(y)
        return convert(T, -Inf)
    end
    yf, λf = convert(T, y), convert(T, λ)
    yp = _primal_val(yf)
    λp = _primal_val(λf)
    (yp < 0 || isnan(λp)) && return convert(T, -Inf)
    if isinf(λp)
        return convert(T, -Inf)
    end
    if yp == 0
        return λp < 0 ? convert(T, -Inf) : -λf
    end
    λp <= 0 && return convert(T, -Inf)
    if yp > 1024
        return _logpmf_poisson_stirling(yf, λf)
    end
    return yf * log(λf) - λf - SpecialFunctions.loggamma(yf + one(T))
end

@inline function _l1mx(t::T) where {T <: Real}
    if abs(_primal_f64(t)) < 1e-3
        return -(t * t) * (T(0.5) + t * (T(-1.0 / 3.0) + t * (T(0.25) + t * (T(-0.2) + t * (T(1.0 / 6.0) - t / T(7.0))))))
    end
    return log1p(t) - t
end

@inline function _stirling_B(w::T) where {T <: Real}
    iw = one(T) / w
    iw2 = iw * iw
    return iw * (T(1.0 / 12.0) + iw2 * (T(-1.0 / 360.0) + iw2 * T(1.0 / 1260.0)))
end

@inline function _logpmf_poisson_stirling(yf::T, λf::T) where {T <: Real}
    δ = λf - yf
    dev = if abs(_primal_f64(δ)) < 1e-3 * _primal_f64(yf)
        yf * _l1mx(δ / yf)
    else
        yf * (log(λf) - log(yf)) - δ
    end
    return dev - T(0.5) * (log(T(2π)) + log(yf)) - _stirling_B(yf)
end

@inline function _safe_loggamma_ad(x::T) where {T <: Real}
    xp = _primal_f64(x)
    if !(x isa AbstractFloat) && 0.0 < xp < 1e-150
        return SpecialFunctions.loggamma(x + one(T)) - _safe_log_ad(x)
    end
    return SpecialFunctions.loggamma(x)
end

@inline function _log1p_ratio(μf::T, ϕf::T) where {T <: Real}
    μp = _primal_val(μf)
    ϕp = _primal_val(ϕf)
    r_p = μp / ϕp
    if isfinite(r_p) && r_p < 1e250
        return log1p(_safe_div_ad(μf, ϕf))
    end
    d_log = _safe_log_ad(μf) - _safe_log_ad(ϕf)
    if _primal_f64(d_log) > 40.0
        return d_log
    end
    return d_log + log1p(exp(-d_log))
end

@inline function _phi_log1p_ratio(μf::T, ϕf::T) where {T <: Real}
    μp = _primal_val(μf)
    ϕp = _primal_val(ϕf)
    r_p = μp / ϕp
    if !(μf isa AbstractFloat && ϕf isa AbstractFloat) &&
       (ϕp < 1e-150 || ϕp > 1e150 || μp < 1e-150 || μp > 1e150) &&
       ϕp > 0.0 && μp >= 0.0
        log1p_r = if isfinite(r_p) && r_p < 1e250
            log1p(r_p)
        else
            dl = log(μp) - log(ϕp)
            dl > 40.0 ? dl : (dl + log1p(exp(-dl)))
        end
        v0 = if r_p < 1e-3
            μp * (1.0 - r_p * (0.5 - r_p * (1.0 / 3.0 - r_p * (0.25 - r_p * (0.2 - r_p / 6.0)))))
        else
            ϕp * log1p_r
        end
        dμ_v = isfinite(r_p) ? (1.0 / (1.0 + r_p)) : 0.0
        dϕ_v = if r_p < 1e-3
            r_p * r_p * (0.5 - r_p * (2.0 / 3.0 - r_p * (0.75 - r_p * (0.8 - (5.0 / 6.0) * r_p))))
        elseif isfinite(r_p)
            log1p_r - r_p / (1.0 + r_p)
        else
            log1p_r - 1.0
        end
        dμ = μf - convert(T, μp)
        dϕ = ϕf - convert(T, ϕp)
        res = convert(T, v0) + convert(T, dμ_v) * dμ + convert(T, dϕ_v) * dϕ
        if _is_nested_dual(μf) || _is_nested_dual(ϕf)
            # Exact 2nd-order terms: g_μμ = -ϕ/(ϕ+μ)^2, g_μϕ = μ/(ϕ+μ)^2, g_ϕϕ = -μ^2/(ϕ*(ϕ+μ)^2)
            l_sum = if μp == 0.0
                log(ϕp)
            elseif ϕp >= μp
                log(ϕp) + log1p(μp / ϕp)
            else
                log(μp) + log1p(ϕp / μp)
            end
            l_gμμ = log(ϕp) - 2.0 * l_sum
            gμμ = l_gμμ > 709.782712893384 ? -Inf : (l_gμμ < -745.1332191019412 ? 0.0 : -exp(l_gμμ))
            gμϕ = if μp == 0.0
                0.0
            else
                l_gμϕ = log(μp) - 2.0 * l_sum
                l_gμϕ > 709.782712893384 ? Inf : (l_gμϕ < -745.1332191019412 ? 0.0 : exp(l_gμϕ))
            end
            gϕϕ = if μp == 0.0
                0.0
            else
                l_gϕϕ = 2.0 * log(μp) - log(ϕp) - 2.0 * l_sum
                l_gϕϕ > 709.782712893384 ? -Inf : (l_gϕϕ < -745.1332191019412 ? 0.0 : -exp(l_gϕϕ))
            end
            res += _scale_partials_safe(0.0, dμ * dμ, 0.5 * gμμ) +
                   _scale_partials_safe(0.0, dμ * dϕ, gμϕ) +
                   _scale_partials_safe(0.0, dϕ * dϕ, 0.5 * gϕϕ)
        end
        return res
    end
    if r_p < 1e-3
        # Exact Poisson-limit Horner expansion avoids μ/ϕ underflow & AD ∂/∂ϕ cancellation
        r = _safe_div_ad(μf, ϕf)
        return μf * (one(T) - r * (convert(T, 0.5) - r * (convert(T, 1.0 / 3.0) - r * (convert(T, 0.25) - r * (convert(T, 0.2) - r / convert(T, 6.0))))))
    end
    return ϕf * _log1p_ratio(μf, ϕf)
end

# Combined `log(ϕ) - ϕ * log(1 + μ/ϕ)` for tiny `ϕ < 1e-150` with nested Duals:
# avoids adding `(-Inf)` (from ∂²log(ϕ)/∂ϕ² = -1/ϕ²) and `(+Inf)` (from ∂²(-ϕ log(1+μ/ϕ))/∂ϕ² = +μ²/(ϕ(ϕ+μ)²)).
@inline function _log_phi_minus_phi_log1p_ratio(μf::T, ϕf::T) where {T <: Real}
    μp = _primal_val(μf)
    ϕp = _primal_val(ϕf)
    r_p = μp / ϕp
    log1p_r = if isfinite(r_p) && r_p < 1e250
        log1p(r_p)
    else
        dl = log(μp) - log(ϕp)
        dl > 40.0 ? dl : (dl + log1p(exp(-dl)))
    end
    phi_l1p = if r_p < 1e-3
        μp * (1.0 - r_p * (0.5 - r_p * (1.0 / 3.0 - r_p * (0.25 - r_p * (0.2 - r_p / 6.0)))))
    else
        ϕp * log1p_r
    end
    v0 = log(ϕp) - phi_l1p
    h_μ = isfinite(r_p) ? -inv(1.0 + r_p) : 0.0
    dϕ_l1p = if r_p < 1e-3
        r_p * r_p * (0.5 - r_p * (2.0 / 3.0 - r_p * (0.75 - r_p * (0.8 - (5.0 / 6.0) * r_p))))
    elseif isfinite(r_p)
        log1p_r - r_p / (1.0 + r_p)
    else
        log1p_r - 1.0
    end
    h_ϕ = isinf(inv(ϕp)) ? Inf : (inv(ϕp) - dϕ_l1p)
    l_sum = if μp == 0.0
        log(ϕp)
    elseif ϕp >= μp
        log(ϕp) + log1p(μp / ϕp)
    else
        log(μp) + log1p(ϕp / μp)
    end
    l_hμμ = log(ϕp) - 2.0 * l_sum
    h_μμ = l_hμμ > 709.782712893384 ? Inf : (l_hμμ < -745.1332191019412 ? 0.0 : exp(l_hμμ))
    h_μϕ = if μp == 0.0
        0.0
    else
        l_hμϕ = log(μp) - 2.0 * l_sum
        l_hμϕ > 709.782712893384 ? -Inf : (l_hμϕ < -745.1332191019412 ? 0.0 : -exp(l_hμϕ))
    end
    l_hϕϕ = -2.0 * log(ϕp)
    h_ϕϕ = l_hϕϕ > 709.782712893384 ? -Inf : -exp(l_hϕϕ)
    dμ = μf - convert(T, μp)
    dϕ = ϕf - convert(T, ϕp)
    return convert(T, v0) +
           _scale_partials_safe(0.0, dμ, h_μ) +
           _scale_partials_safe(0.0, dϕ, h_ϕ) +
           _scale_partials_safe(0.0, dμ * dμ, 0.5 * h_μμ) +
           _scale_partials_safe(0.0, dμ * dϕ, h_μϕ) +
           _scale_partials_safe(0.0, dϕ * dϕ, 0.5 * h_ϕϕ)
end

@inline function _ldexp_ad(x::T, e::Int) where {T <: Real}
    e == 0 && return x
    if -1020 <= e <= 1020
        return x * ldexp(1.0, e)
    end
    e1 = clamp(e ÷ 2, -1020, 1020)
    e2 = e - e1
    if -1020 <= e2 <= 1020
        return (x * ldexp(1.0, e1)) * ldexp(1.0, e2)
    end
    e3 = clamp(e2 ÷ 2, -1020, 1020)
    return ((x * ldexp(1.0, e1)) * ldexp(1.0, e3)) * ldexp(1.0, e2 - e3)
end

@inline function _dual_has_inf(x)::Bool
    if x isa Union{AbstractFloat, Integer}
        return false
    end
    if hasproperty(x, :partials)
        for p in x.partials
            if !isfinite(_primal_val(p)) || _dual_has_inf(p)
                return true
            end
        end
        return false
    end
    if hasproperty(x, :der)
        return !isfinite(_primal_val(x.der))
    end
    return false
end

@inline function _log_affine_mean_ad(ρ_T::T, sig_T::T, bg_T::T) where {T <: Real}
    ρp = _primal_val(ρ_T)
    sp = _primal_val(sig_T)
    bgp = _primal_val(bg_T)
    has_prod = (ρp > 0 && sp > 0)
    has_bg = (bgp > 0)
    eρ = ρp > 0 ? frexp(ρp)[2] : 0
    es = sp > 0 ? frexp(sp)[2] : 0
    eb = has_bg ? frexp(bgp)[2] : 0
    e_scale = if has_prod && has_bg
        max(eρ + es, eb)
    elseif has_prod
        eρ + es
    else
        eb
    end
    s_bg = _ldexp_ad(bg_T, -e_scale)
    s_prod = if has_prod
        sh_ρ = -eρ
        sh_s = -es
        sh_rem = (eρ + es) - e_scale # <= 0
        if sh_rem < 0
            # Reduce positive shifts symmetrically so neither factor overflows subnormal Dual partials
            if sh_ρ > 0 && sh_s > 0
                d_each = min(sh_ρ, sh_s, (-sh_rem) ÷ 2)
                sh_ρ -= d_each; sh_s -= d_each; sh_rem += 2 * d_each
            end
            if sh_rem < 0 && sh_ρ > 0
                d1 = min(sh_ρ, -sh_rem)
                sh_ρ -= d1; sh_rem += d1
            end
            if sh_rem < 0 && sh_s > 0
                d2 = min(sh_s, -sh_rem)
                sh_s -= d2; sh_rem += d2
            end
        end
        sh_ρ = clamp(sh_ρ, -1020, 1020)
        sh_s = clamp(sh_s, -1020, 1020)
        sh_rem = -e_scale - sh_ρ - sh_s
        _ldexp_ad(_ldexp_ad(ρ_T, sh_ρ) * _ldexp_ad(sig_T, sh_s), sh_rem)
    elseif ρp == 0 && sp > 0
        sh_s = es < -1020 ? 0 : clamp(-es, -1020, 1020)
        sh_ρ = clamp(-e_scale - sh_s, -1020, 1020)
        sh_rem = -e_scale - sh_s - sh_ρ
        _ldexp_ad(_ldexp_ad(ρ_T, sh_ρ) * _ldexp_ad(sig_T, sh_s), sh_rem)
    elseif sp == 0 && ρp > 0
        sh_ρ = eρ < -1020 ? 0 : clamp(-eρ, -1020, 1020)
        sh_s = clamp(-e_scale - sh_ρ, -1020, 1020)
        sh_rem = -e_scale - sh_ρ - sh_s
        _ldexp_ad(_ldexp_ad(ρ_T, sh_ρ) * _ldexp_ad(sig_T, sh_s), sh_rem)
    else
        h1 = e_scale ÷ 2
        _ldexp_ad(ρ_T, -h1) * _ldexp_ad(sig_T, -(e_scale - h1))
    end
    return log(s_bg + s_prod) + convert(T, Float64(e_scale) * log(2.0))
end

@inline function _logpmf_negbin_logmean(y::Real, log_μ::Real, ϕ::Real)
    T = promote_type(typeof(y), typeof(log_μ), typeof(ϕ), Float64)
    yp = _primal_val(y)
    ϕp = _primal_val(ϕ)
    lμp = _primal_val(log_μ)
    if !isfinite(yp) || !isinteger(yp) || yp < 0 || isnan(ϕp) || ϕp <= 0 || isnan(lμp) || (isinf(lμp) && lμp > 0)
        return convert(T, -Inf)
    end
    yf, lμ, ϕf = convert(T, y), convert(T, log_μ), convert(T, ϕ)
    if isinf(ϕp) && ϕp > 0
        μ_lim = (lμp < -740.0 || _dual_has_inf(lμ)) ? zero(T) : exp(lμ)
        if yp > 0 && _primal_val(μ_lim) <= floatmin(Float64) * 1e6
            return yf * lμ - μ_lim - SpecialFunctions.loggamma(yf + one(T))
        end
        return _logpmf_poisson(yf, μ_lim)
    end
    lϕ = _safe_log_ad(ϕf)
    diff_l = lμ - lϕ
    diff_lp = _primal_val(diff_l)
    has_inf_lμ = _dual_has_inf(lμ)
    has_inf_lϕ = _dual_has_inf(lϕ)
    if has_inf_lμ || has_inf_lϕ
        # Exact non-cancelling chain rule when lμ or lϕ carries an infinite AD partial
        base = convert(T, _logpmf_negbin_logmean(y, lμp, ϕp))
        slope_lμ = if diff_lp <= 0.0
            e_d = exp(diff_lp)
            (yp - ϕp * e_d) / (1.0 + e_d)
        else
            e_m = exp(-diff_lp)
            (yp * e_m - ϕp) / (1.0 + e_m)
        end
        log1p_ed = diff_lp > 40.0 ? diff_lp : (diff_lp > 0.0 ? (diff_lp + log1p(exp(-diff_lp))) : log1p(exp(diff_lp)))
        sig_ed = diff_lp <= 0.0 ? (exp(diff_lp) / (1.0 + exp(diff_lp))) : (1.0 / (1.0 + exp(-diff_lp)))
        num_rat = yp == 0 ? 0.0 : (diff_lp <= 0.0 ? ((exp(diff_lp) - (yp - 1.0)) / (1.0 + exp(diff_lp))) :
                                                    ((1.0 - (yp - 1.0) * exp(-diff_lp)) / (1.0 + exp(-diff_lp))))
        s_rest = yp == 0 ? (sig_ed - log1p_ed) :
                 ((SpecialFunctions.digamma(yp + ϕp) - SpecialFunctions.digamma(1.0 + ϕp)) + sig_ed - log1p_ed)
        # Combine lμ and singular (num_rat / ϕp) * ϕf slot-by-slot so co-varying (μ, ϕ) never form (+Inf)+(-Inf)=NaN
        t_comb = if has_inf_lμ && num_rat != 0.0 && isinf(num_rat / ϕp)
            _combine_ratio_partials_2(0.0, lμ, slope_lμ, 1.0, ϕf, num_rat, ϕp)
        else
            r_tmp = zero(T)
            if slope_lμ != 0.0 && (has_inf_lμ || !(lμ isa AbstractFloat))
                r_tmp += _scale_partials_safe(0.0, lμ, slope_lμ)
            end
            if num_rat != 0.0 && (has_inf_lϕ || !(ϕf isa AbstractFloat))
                r_tmp += _scale_partials_log_safe(0.0, num_rat > 0.0 ? ϕf : -ϕf, log(abs(num_rat)) - log(ϕp))
            end
            r_tmp
        end
        if s_rest != 0.0 && (has_inf_lϕ || !(ϕf isa AbstractFloat))
            t_comb += _scale_partials_safe(0.0, ϕf, s_rest)
        end
        return base + t_comb
    end
    # lϕ - log_sum = -log1p(exp(diff_l)) = -(diff_l + log1p(exp(-diff_l))) when diff_l >= 0
    neg_l1p = if diff_lp >= 0
        diff_lp > 40.0 ? -diff_l : -(diff_l + log1p(exp(-diff_l)))
    elseif diff_lp < -740.0
        zero(T)
    else
        -log1p(exp(diff_l))
    end
    phi_neg_l1p = if diff_lp < -7.0
        if lμp < -740.0
            zero(T)
        elseif diff_lp < -740.0
            -exp(lμ)
        else
            r_ex = exp(diff_l)
            -exp(lμ) * (one(T) - r_ex * (convert(T, 0.5) - r_ex * (convert(T, 1.0 / 3.0) - r_ex * (convert(T, 0.25) - r_ex * (convert(T, 0.2) - r_ex / convert(T, 6.0))))))
        end
    else
        ϕf * neg_l1p
    end
    if yp == 0
        return phi_neg_l1p
    end
    lμ_minus_sum = if diff_lp >= 0
        diff_lp > 40.0 ? zero(T) : -log1p(exp(-diff_l))
    elseif diff_lp < -740.0
        diff_l
    else
        diff_l - log1p(exp(diff_l))
    end
    if yp <= 1024 && ϕp > 1e-100 && (ϕp > 1e5 * max(one(yp), yp) || diff_lp < -5.0)
        yi = Int(yp)
        # Rising-factorial form: ∑_{j=0}^{y-1} log(ϕ + j) - loggamma(y+1) = y*log(ϕ) + ∑ log1p(j/ϕ) - loggamma(y+1)
        # Combined with ϕ*(lϕ - log_sum) + y*(lμ - log_sum) = y*lμ + ϕ*neg_l1p + y*neg_l1p + ∑ log1p(j/ϕ) - loggamma(y+1)
        acc = yf * lμ - SpecialFunctions.loggamma(yf + one(T)) + phi_neg_l1p + yf * neg_l1p
        for j in 0:(yi - 1)
            acc += log1p(convert(T, j) / ϕf)
        end
        return acc
    elseif yp > 1024 && ϕp > 1e5 * yp
        # Stirling rising-factorial log(Γ(ϕ+y)/Γ(ϕ)) = y*log(ϕ) + (ϕ+y-1/2)*log1p(y/ϕ) - y + _stirling_B(ϕ+y) - _stirling_B(ϕ)
        r_yϕ = yf / ϕf
        log_rf = yf * lϕ + (ϕf + yf - convert(T, 0.5)) * log1p(r_yϕ) - yf +
                 _stirling_B(ϕf + yf) - _stirling_B(ϕf)
        return log_rf - SpecialFunctions.loggamma(yf + one(T)) + phi_neg_l1p + yf * lμ_minus_sum
    elseif yp > 1024 && ϕp <= 1e5 * yp
        # Cancellation-free Stirling log(Γ(y+ϕ)/Γ(y+1)) avoids loggamma(y+ϕ) - loggamma(y+1) rounding to 0 at huge y
        r_ϕy = ϕf / yf
        r_1y = one(T) / yf
        log_gamma_ratio = (ϕf - one(T)) * log(yf) + yf * (_l1mx(r_ϕy) - _l1mx(r_1y)) +
                          (ϕf - convert(T, 0.5)) * log1p(r_ϕy) - convert(T, 0.5) * log1p(r_1y) +
                          _stirling_B(yf + ϕf) - _stirling_B(yf + one(T))
        return log_gamma_ratio - _safe_loggamma_ad(ϕf) + phi_neg_l1p + yf * lμ_minus_sum
    end
    return SpecialFunctions.loggamma(ϕf + yf) - _safe_loggamma_ad(ϕf) -
           SpecialFunctions.loggamma(yf + one(T)) + phi_neg_l1p + yf * lμ_minus_sum
end

@inline function _logpmf_negbin_mean_disp(y::Real, μ::Real, ϕ::Real)
    T = promote_type(typeof(y), typeof(μ), typeof(ϕ), Float64)
    yp_raw = _primal_val(y)
    if !isfinite(yp_raw) || !isinteger(yp_raw)
        return convert(T, -Inf)
    end
    yf, μf, ϕf = convert(T, y), convert(T, μ), convert(T, ϕ)
    yp = _primal_val(yf)
    ϕp = _primal_val(ϕf)
    μp = _primal_val(μf)
    (yp < 0 || isnan(μp) || isnan(ϕp) || ϕp <= 0) && return convert(T, -Inf)
    if isinf(ϕp) && ϕp > 0
        return _logpmf_poisson(yf, μf)
    end
    if yp == 0
        return μp < 0 ? convert(T, -Inf) : (isinf(μp) ? convert(T, -Inf) : (-_phi_log1p_ratio(μf, ϕf)))
    end
    (μp <= 0 || isinf(μp)) && return convert(T, -Inf)
    # NB(r = ϕ, p = ϕ / (ϕ + μ))
    if isinteger(yp) && yp <= 1024 && ϕp > 1e-100 && (ϕp > 1e5 * max(one(yp), yp) || μp < 0.01 * ϕp || !isfinite(ϕp + μp))
        yi = Int(yp)
        # Exact rising-factorial form avoiding loggamma(ϕ+y) - loggamma(ϕ) cancellation & ϕ + μ overflow:
        # ∑_{j=0}^{y-1} log((ϕ + j) / (ϕ + μ)) + y*log(μ) - loggamma(y+1) - ϕ*log(1 + μ/ϕ)
        # Note: log((ϕ + j)/(ϕ + μ)) = log1p(j/ϕ) - log1p(μ/ϕ) (overflow-free even at ϕ = μ = 1e308!)
        l1p_r = _log1p_ratio(μf, ϕf)
        acc = yf * log(μf) - SpecialFunctions.loggamma(yf + one(T)) - _phi_log1p_ratio(μf, ϕf) - yf * l1p_r
        for j in 0:(yi - 1)
            acc += log1p(convert(T, j) / ϕf)
        end
        return acc
    elseif yp > 1024
        # Centered Stirling deviance avoids catastrophic loggamma cancellation for all large y
        if log(ϕp) > log(1e12) + 2.0 * log(max(one(yp), yp, μp))
            return _logpmf_poisson_stirling(yf, μf)
        elseif ϕp >= 16
            s_scale = max(yp, μp, ϕp)
            inv_s = inv(s_scale)
            ys = yf * inv_s
            μs = μf * inv_s
            ϕs = ϕf * inv_s
            δs = μs - ys
            yϕs = ys + ϕs
            μϕs = μs + ϕs
            dev = if abs(_primal_val(δs)) < 1e-3 * _primal_val(ys)
                l_yϕ = _l1mx(δs / yϕs)
                yf * _l1mx(δs / ys) - yf * l_yϕ - ϕf * l_yϕ
            else
                # Exact cancellation-free identity (scaled to avoid y+ϕ or μ+ϕ overflow at 1e308,
                # using direct log(μf) - log(yf) when μs underflows to 0):
                r_nb = (δs / ys) * (ϕs / μϕs)
                t1 = _primal_val(r_nb) > -0.5 ?
                     (yf * log1p(r_nb)) :
                     (yf * (log(μf) - log(yf) - (log(μϕs) - log(yϕs))))
                t2 = abs(_primal_val(δs)) < 0.5 * _primal_val(yϕs) ?
                     ϕf * log1p(δs / yϕs) :
                     ϕf * (log(μϕs) - log(yϕs))
                t1 - t2
            end
            # Variance at y is y * (y + ϕ) / ϕ => -0.5 * log(2π * y * (y + ϕ) / ϕ)
            half_log = T(0.5) * (log(T(2π)) + (ϕp >= yp ? (log(yf) + log1p(yf / ϕf)) :
                                                          (T(2) * log(yf) - log(ϕf) + log1p(ϕf / yf))))
            st_yϕ = isfinite(yp + ϕp) ? _stirling_B(yf + ϕf) : zero(T)
            return dev - half_log + st_yϕ - _stirling_B(ϕf) - _stirling_B(yf)
        else
            # Large y, small ϕ (< 16): Stirling for loggamma(y + ϕ) - loggamma(y + 1), exact loggamma(ϕ)
            yϕ = yf + ϕf
            lg_diff = (ϕf - one(T)) * log(yf) + (yϕ - T(0.5)) * log1p(ϕf / yf) - ϕf +
                      _stirling_B(yϕ) - _stirling_B(yf)
            if 0.0 < ϕp < 1e-150 && (_is_nested_dual(ϕf) || _is_nested_dual(μf))
                return lg_diff - SpecialFunctions.loggamma(ϕf + one(T)) +
                       _log_phi_minus_phi_log1p_ratio(μf, ϕf) - yf * _log1p_ratio(ϕf, μf)
            end
            return lg_diff - _safe_loggamma_ad(ϕf) - _phi_log1p_ratio(μf, ϕf) - yf * _log1p_ratio(ϕf, μf)
        end
    end
    if 0.0 < ϕp < 1e-150 && (_is_nested_dual(ϕf) || _is_nested_dual(μf))
        return SpecialFunctions.loggamma(yf + ϕf) -
               SpecialFunctions.loggamma(ϕf + one(T)) -
               SpecialFunctions.loggamma(yf + one(T)) +
               _log_phi_minus_phi_log1p_ratio(μf, ϕf) -
               yf * _log1p_ratio(ϕf, μf)
    end
    return SpecialFunctions.loggamma(yf + ϕf) -
           _safe_loggamma_ad(ϕf) -
           SpecialFunctions.loggamma(yf + one(T)) -
           _phi_log1p_ratio(μf, ϕf) -
           yf * _log1p_ratio(ϕf, μf)
end

# ---------------------------------------------------------------------------
# observe(obs, sol; ...)
# ---------------------------------------------------------------------------

function _draw_from_base(obs::BinomialReporting, sig::Vector{Float64}, rng::AbstractRNG)
    ρ = Float64(obs.ρ)
    counts = Vector{Int}(undef, length(sig))
    expected = Vector{Float64}(undef, length(sig))
    for k in eachindex(sig)
        sk = sig[k]
        (isfinite(sk) && isinteger(sk) && sk >= 0) ||
            throw(DomainError(sk, "BinomialReporting requires non-negative integer trial counts; got $sk at index $k."))
        nk = Int(sk)
        expected[k] = ρ * sk
        counts[k] = nk == 0 ? 0 : rand(rng, Binomial(nk, ρ))
    end
    return counts, expected
end

function _draw_from_base(obs::PoissonReporting, sig::Vector{Float64}, rng::AbstractRNG)
    ρ = Float64(obs.ρ)
    bg = Float64(obs.background)
    counts = Vector{Int}(undef, length(sig))
    expected = Vector{Float64}(undef, length(sig))
    for k in eachindex(sig)
        λ = max(0.0, ρ * sig[k] + bg)
        expected[k] = λ
        counts[k] = λ == 0.0 ? 0 : (λ >= 9.0e18 || !isfinite(λ) ? typemax(Int) : rand(rng, Poisson(λ)))
    end
    return counts, expected
end

function _draw_from_base(obs::NegativeBinomialReporting, sig::Vector{Float64}, rng::AbstractRNG)
    ρ = Float64(obs.ρ)
    ϕ = Float64(obs.ϕ)
    bg = Float64(obs.background)
    counts = Vector{Int}(undef, length(sig))
    expected = Vector{Float64}(undef, length(sig))
    for k in eachindex(sig)
        μ = max(0.0, ρ * sig[k] + bg)
        expected[k] = μ
        θ_g = μ / ϕ
        if μ == 0.0
            counts[k] = 0
        elseif θ_g == 0.0 || ϕ >= 1e12 * max(1.0, μ)
            # Exact Poisson limit when ϕ / (ϕ + μ) rounds near 1.0 (or μ/ϕ underflows to 0)
            counts[k] = (μ >= 9.0e18 || !isfinite(μ)) ? typemax(Int) : rand(rng, Poisson(μ))
        elseif !isfinite(θ_g)
            g_unit = rand(rng, Gamma(ϕ, 1.0))
            if g_unit == 0.0
                counts[k] = 0
            else
                λ_g = exp(log(g_unit) + log(μ) - log(ϕ))
                counts[k] = λ_g == 0.0 ? 0 : ((isfinite(λ_g) && λ_g < 9.0e18) ? rand(rng, Poisson(λ_g)) : typemax(Int))
            end
        else
            # Gamma-Poisson mixture is exact and numerically stable across all finite ϕ > 0
            λ_g = rand(rng, Gamma(ϕ, θ_g))
            counts[k] = λ_g == 0.0 ? 0 : ((isfinite(λ_g) && λ_g < 9.0e18) ? rand(rng, Poisson(λ_g)) : typemax(Int))
        end
    end
    return counts, expected
end

function _convolve_signal(sig::AbstractVector{<:Real}, weights::AbstractVector{<:Real})
    T = promote_type(eltype(sig), eltype(weights), Float64)
    M = length(sig)
    L = length(weights)
    out = zeros(T, M)
    @inbounds for k in 1:M
        acc = zero(T)
        for lag in 0:min(k - 1, L - 1)
            acc += weights[lag + 1] * sig[k - lag]
        end
        out[k] = acc
    end
    return out
end

"""
    observe(obs::AbstractObservationModel, sol::SellkeSolution;
            times, species = nothing, mode = :incidence, direction = :auto,
            rng = Random.default_rng())

Simulate noisy epidemic observations from a latent `SellkeSolution` under observation
model `obs`. Returns a `NamedTuple` `(times, counts, expected, true_signal)`.
"""
function observe(obs::AbstractObservationModel, sol::SellkeSolution;
                 times::AbstractVector{<:Real},
                 species = nothing,
                 mode::Symbol = :incidence,
                 direction::Symbol = :auto,
                 rng::AbstractRNG = Random.default_rng())
    ts = Float64[Float64(t) for t in times]
    if obs isa PrevalenceSurvey
        if species !== nothing
            sp_chk = species isa Symbol ? species : _species_symbol(species)
            sp_chk === obs.species ||
                throw(ArgumentError("PrevalenceSurvey is configured for species `:$(obs.species)` but `species = :$sp_chk` was passed."))
        end
        if mode !== :prevalence && mode !== :incidence
            throw(ArgumentError("Unsupported observation `mode = :$mode` for PrevalenceSurvey."))
        end
        prev = _extract_prevalence_ratios(obs, sol, ts)
        if obs.n_tested isa Vector{Int}
            length(obs.n_tested) == length(ts) ||
                throw(ArgumentError("PrevalenceSurvey `n_tested` vector length ($(length(obs.n_tested))) must match `times` length ($(length(ts)))."))
        end
        se = Float64(obs.sensitivity)
        sp = Float64(obs.specificity)
        counts = Vector{Int}(undef, length(ts))
        expected = Vector{Float64}(undef, length(ts))
        for k in eachindex(ts)
            nt_k = obs.n_tested isa Vector{Int} ? obs.n_tested[k] : obs.n_tested
            p_pos = clamp(se * prev[k] + (1.0 - sp) * (1.0 - prev[k]), 0.0, 1.0)
            expected[k] = nt_k * p_pos
            counts[k] = nt_k == 0 ? 0 : rand(rng, Binomial(nt_k, p_pos))
        end
        return (times = ts, counts = counts, expected = expected, true_signal = prev, bin_edges = ts)
    elseif obs isa DelayedReporting
        raw_sig = _extract_signal_from_solution(sol, ts; species = species, mode = mode, direction = direction)
        w_f = Float64[Float64(w) for w in obs.delay_weights]
        # Deterministic expected-signal convolution matching observation_loglikelihood identically
        del_sig = _convolve_signal(raw_sig, w_f)
        counts, expected = _draw_from_base(obs.base, del_sig, rng)
        obs_times = mode === :incidence ? ts[2:end] : ts
        return (times = obs_times, counts = counts, expected = expected, true_signal = del_sig, bin_edges = ts)
    else
        sig = _extract_signal_from_solution(sol, ts; species = species, mode = mode, direction = direction)
        counts, expected = _draw_from_base(obs, sig, rng)
        obs_times = mode === :incidence ? ts[2:end] : ts
        return (times = obs_times, counts = counts, expected = expected, true_signal = sig, bin_edges = ts)
    end
end

# ---------------------------------------------------------------------------
# observation_loglikelihood(obs, sol, y_obs; ...) — AD-safe!
# ---------------------------------------------------------------------------

function _loglik_from_base(obs::BinomialReporting, sig::AbstractVector{<:Real},
                           y_obs::AbstractVector{<:Real})
    T = promote_type(typeof(obs.ρ), eltype(sig), eltype(y_obs), Float64)
    ll = zero(T)
    for k in eachindex(y_obs)
        ll += _logpmf_binomial(y_obs[k], sig[k], obs.ρ)
    end
    return ll
end

function _loglik_from_base(obs::PoissonReporting, sig::AbstractVector{<:Real},
                           y_obs::AbstractVector{<:Real})
    T = promote_type(typeof(obs.ρ), typeof(obs.background), eltype(sig), eltype(y_obs), Float64)
    ρ_T = convert(T, obs.ρ)
    bg_T = convert(T, obs.background)
    ll = zero(T)
    for k in eachindex(y_obs)
        sig_T = convert(T, sig[k])
        prod_k = ρ_T * sig_T
        λ_k = prod_k + bg_T
        if _primal_val(λ_k) <= floatmin(Float64) * 1e6 && _primal_val(y_obs[k]) != 0 &&
           ((_primal_val(obs.ρ) > 0 && _primal_val(sig[k]) > 0) || _primal_val(obs.background) > 0)
            # Underflowing or subnormal positive mean -> evaluate directly in log-mean space
            # so ForwardDiff never forms 1/λ_k overflow on positive subnormals.
            yp = _primal_val(y_obs[k])
            if !isfinite(yp) || !isinteger(yp) || yp < 0
                return convert(T, -Inf)
            else
                yf = convert(T, y_obs[k])
                log_λ = _log_affine_mean_ad(ρ_T, sig_T, bg_T)
                ll += yf * log_λ - SpecialFunctions.loggamma(yf + one(T)) - λ_k
            end
        else
            ll += _logpmf_poisson(y_obs[k], λ_k)
        end
    end
    return ll
end

function _loglik_from_base(obs::NegativeBinomialReporting, sig::AbstractVector{<:Real},
                           y_obs::AbstractVector{<:Real})
    T = promote_type(typeof(obs.ρ), typeof(obs.ϕ), typeof(obs.background), eltype(sig), eltype(y_obs), Float64)
    ρ_T = convert(T, obs.ρ)
    bg_T = convert(T, obs.background)
    ll = zero(T)
    for k in eachindex(y_obs)
        sig_T = convert(T, sig[k])
        prod_k = ρ_T * sig_T
        μ_k = prod_k + bg_T
        ρp = _primal_val(obs.ρ)
        sp = _primal_val(sig[k])
        bgp = _primal_val(obs.background)
        is_ovf = isinf(_primal_val(μ_k)) && _primal_val(μ_k) > 0
        is_unf = _primal_val(μ_k) <= floatmin(Float64) * 1e6 && _primal_val(y_obs[k]) != 0
        if (is_ovf || is_unf) && isfinite(ρp) && isfinite(sp) && isfinite(bgp) &&
           ((ρp > 0 && sp > 0) || (is_unf && bgp > 0))
            μp_k = _primal_val(μ_k)
            ϕp_k = _primal_val(obs.ϕ)
            yp_k = _primal_val(y_obs[k])
            if is_unf && μp_k > 0.0 && ϕp_k > 0.0 && isfinite(ϕp_k) && isfinite(yp_k) && isinteger(yp_k) && yp_k >= 0 &&
               !(μ_k isa AbstractFloat && obs.ϕ isa AbstractFloat) && !_is_nested_dual(μ_k) && !_is_nested_dual(obs.ϕ)
                # Exact slot-by-slot combination on finite-partial (μ_k, ϕ) before log(μ_k) overflows ∂/∂μ to +Inf
                lμp_k = log(μp_k)
                diff_lp = lμp_k - log(ϕp_k)
                v0 = _logpmf_negbin_logmean(yp_k, lμp_k, ϕp_k)
                slope_lμ = diff_lp <= 0.0 ? ((yp_k - ϕp_k * exp(diff_lp)) / (1.0 + exp(diff_lp))) :
                                            ((yp_k * exp(-diff_lp) - ϕp_k) / (1.0 + exp(-diff_lp)))
                log1p_ed = diff_lp > 40.0 ? diff_lp : (diff_lp > 0.0 ? (diff_lp + log1p(exp(-diff_lp))) : log1p(exp(diff_lp)))
                sig_ed = diff_lp <= 0.0 ? (exp(diff_lp) / (1.0 + exp(diff_lp))) : (1.0 / (1.0 + exp(-diff_lp)))
                num_rat = yp_k == 0 ? 0.0 : (diff_lp <= 0.0 ? ((exp(diff_lp) - (yp_k - 1.0)) / (1.0 + exp(diff_lp))) :
                                                              ((1.0 - (yp_k - 1.0) * exp(-diff_lp)) / (1.0 + exp(-diff_lp))))
                s_rest = yp_k == 0 ? (sig_ed - log1p_ed) :
                         ((SpecialFunctions.digamma(yp_k + ϕp_k) - SpecialFunctions.digamma(1.0 + ϕp_k)) + sig_ed - log1p_ed)
                ϕ_T = convert(T, obs.ϕ)
                ll += _combine_ratio_partials_2(v0, μ_k, slope_lμ, μp_k, ϕ_T, num_rat, ϕp_k) +
                      _scale_partials_safe(0.0, ϕ_T, s_rest)
            else
                log_μ = _log_affine_mean_ad(ρ_T, sig_T, bg_T)
                ll += _logpmf_negbin_logmean(y_obs[k], log_μ, obs.ϕ)
            end
        else
            ll += _logpmf_negbin_mean_disp(y_obs[k], μ_k, obs.ϕ)
        end
    end
    return ll
end

"""
    observation_loglikelihood(obs::AbstractObservationModel, sol::SellkeSolution,
                              y_obs::AbstractVector{<:Real};
                              times, species = nothing, mode = :incidence,
                              direction = :auto)
    observation_loglikelihood(obs::AbstractObservationModel,
                              signal::AbstractVector{<:Real},
                              y_obs::AbstractVector{<:Real})

Evaluate the exact log-likelihood `log P(y_obs | sol, obs)` (or directly from a
pre-extracted `signal` vector) in generic `Real` arithmetic (compatible with
`ForwardDiff.jl` dual numbers). For count-based models (`BinomialReporting`,
`PoissonReporting`, `NegativeBinomialReporting`, `DelayedReporting`), `signal` is
the vector from `observed_signal(sol, times; ...)`; for `PrevalenceSurvey`, `signal`
must be a vector of prevalence proportions in `[0, 1]` (not raw counts).
"""
function observation_loglikelihood(obs::AbstractObservationModel,
                                   signal::AbstractVector{<:Real},
                                   y_obs::AbstractVector{<:Real})
    length(y_obs) == length(signal) ||
        throw(ArgumentError("`y_obs` length ($(length(y_obs))) must match `signal` length ($(length(signal)))."))
    if obs isa PrevalenceSurvey
        if obs.n_tested isa Vector{Int}
            length(obs.n_tested) == length(signal) ||
                throw(ArgumentError("PrevalenceSurvey `n_tested` vector length ($(length(obs.n_tested))) must match `signal` length ($(length(signal)))."))
        end
        T = promote_type(typeof(obs.sensitivity), typeof(obs.specificity), eltype(signal), eltype(y_obs), Float64)
        ll = zero(T)
        for k in eachindex(y_obs)
            nt_k = obs.n_tested isa Vector{Int} ? obs.n_tested[k] : obs.n_tested
            prev_k = signal[k]
            pk_p = _primal_val(prev_k)
            if !(pk_p >= 0 && pk_p <= 1)
                return convert(T, -Inf)
            end
            p_pos = obs.sensitivity * prev_k + (one(T) - obs.specificity) * (one(T) - prev_k)
            p_neg = (one(T) - obs.sensitivity) * prev_k + obs.specificity * (one(T) - prev_k)
            ll += _logpmf_binomial(y_obs[k], nt_k, p_pos; q = p_neg)
        end
        return ll
    elseif obs isa DelayedReporting
        del_sig = _convolve_signal(signal, obs.delay_weights)
        return _loglik_from_base(obs.base, del_sig, y_obs)
    else
        return _loglik_from_base(obs, signal, y_obs)
    end
end

function observation_loglikelihood(obs::AbstractObservationModel,
                                   sol::SellkeSolution,
                                   y_obs::AbstractVector{<:Real};
                                   times::AbstractVector{<:Real},
                                   species = nothing,
                                   mode::Symbol = :incidence,
                                   direction::Symbol = :auto)
    ts = Float64[Float64(t) for t in times]
    if obs isa PrevalenceSurvey
        if species !== nothing
            sp_chk = species isa Symbol ? species : _species_symbol(species)
            sp_chk === obs.species ||
                throw(ArgumentError("PrevalenceSurvey is configured for species `:$(obs.species)` but `species = :$sp_chk` was passed."))
        end
        length(y_obs) == length(ts) ||
            throw(ArgumentError("PrevalenceSurvey `y_obs` length ($(length(y_obs))) must match `times` length ($(length(ts)))."))
        prev = _extract_prevalence_ratios(obs, sol, ts)
        return observation_loglikelihood(obs, prev, y_obs)
    else
        sig = _extract_signal_from_solution(sol, ts; species = species, mode = mode, direction = direction)
        return observation_loglikelihood(obs, sig, y_obs)
    end
end

# ===========================================================================
# Keyed First-Report Marks & Cohort Multinomial Allocation (ADR-011 / S2)
# ===========================================================================
#
# Semantically keyed observation samplers strictly decoupled from infection
# thresholds Q_i (using dedicated Philox4x64 lanes LANE_OBS_CAPTURE / LANE_OBS_DELAY).
# Preserves `DelayedReporting`'s intentional rejection of `BinomialReporting` /
# `PrevalenceSurvey` and never silently substitutes a product likelihood for
# delayed binomial calendar totals.

@inline function _obs_u64_id(x::Integer)::UInt64
    return x isa UInt64 ? x : reinterpret(UInt64, Int64(x))
end

@inline function _pack_obs_stream_attempt(stream_id::Integer, attempt::Integer)::UInt64
    sid = Int64(stream_id)
    att = Int64(attempt)
    (0 <= sid <= Int64(typemax(UInt32))) ||
        throw(ArgumentError("stream_id must lie in 0:$(typemax(UInt32)); got $stream_id."))
    (1 <= att <= Int64(typemax(UInt32))) ||
        throw(ArgumentError("attempt must lie in 1:$(typemax(UInt32)); got $attempt."))
    return (UInt64(sid) << 32) | UInt64(att)
end

function _validate_first_report_params(α::Real, delay_pmf::AbstractVector{<:Real},
                                       tail_prob::Real)::Tuple{Float64, Vector{Float64}, Float64}
    αf = Float64(α)
    (isfinite(αf) && 0.0 <= αf <= 1.0) ||
        throw(DomainError(α, "Capture probability α must lie in [0, 1]; got $α."))
    tp = Float64(tail_prob)
    (isfinite(tp) && 0.0 <= tp <= 1.0) ||
        throw(DomainError(tail_prob, "tail_prob must lie in [0, 1]; got $tail_prob."))
    isempty(delay_pmf) &&
        throw(ArgumentError("delay_pmf must be non-empty (lag 0, 1, ..., D)."))
    h = Vector{Float64}(undef, length(delay_pmf))
    s = 0.0
    for (idx, raw_h) in enumerate(delay_pmf)
        hi = Float64(raw_h)
        (isfinite(hi) && hi >= 0.0) ||
            throw(DomainError(raw_h, "delay_pmf entries must be finite and non-negative; got $raw_h."))
        @inbounds h[idx] = hi
        s += hi
    end
    tot = s + tp
    abs(tot - 1.0) <= 1e-9 ||
        throw(DomainError(tot, "sum(delay_pmf) + tail_prob must equal 1 (within 1e-9); got $tot."))
    # Normalize accepted masses within tolerance so rounding residuals cannot become phantom :never mass (E13)
    if tot != 1.0
        inv_tot = 1.0 / tot
        @inbounds for idx in eachindex(h)
            h[idx] *= inv_tot
        end
        tp *= inv_tot
    end
    return αf, h, tp
end

@inline function _invert_discrete_delay(h::Vector{Float64}, tp::Float64, u::Float64)::Union{Nothing, Int}
    acc = 0.0
    @inbounds for i in eachindex(h)
        acc += h[i]
        if u <= acc
            return i - 1
        end
    end
    if tp > 0.0
        return nothing
    end
    # Rounding guard on the final positive support atom
    @inbounds for i in length(h):-1:1
        if h[i] > 0.0
            return i - 1
        end
    end
    return 0
end

"""
    FirstReportMark

Result of `mark_first_report` or `mark_first_report_hazard` representing one
individual's first-report observation outcome, separating never-captured (`:never`),
truncated-tail (`:tail`), captured-after-cutoff (`:late`), and visible (`:reported`)
outcomes.
"""
struct FirstReportMark
    captured::Bool
    delay::Union{Nothing, Int}
    report_step::Union{Nothing, Int}
    visible::Bool
    status::Symbol
    method::Symbol
end

function Base.show(io::IO, m::FirstReportMark)
    print(io, "FirstReportMark(status=:", m.status,
          ", captured=", m.captured,
          ", delay=", m.delay,
          ", report_step=", m.report_step,
          ", visible=", m.visible,
          ", method=:", m.method, ")")
end

"""
    mark_first_report(noise::AbstractSellkeNoise, entry_step::Integer, α::Real,
                      delay_pmf::AbstractVector{<:Real};
                      entity_id::Integer, episode_id::Integer = 1, attempt::Integer = 1,
                      tail_prob::Real = 0.0, cutoff::Union{Nothing, Integer} = nothing,
                      method::Symbol = :two_draw) -> FirstReportMark

Generate a semantically keyed individual first-report mark strictly independent of
the infection resistance threshold `Q_i`, using `LANE_OBS_CAPTURE` and `LANE_OBS_DELAY`.

Supported marginally equivalent methods (ADR-011 / S2):
- `:two_draw` *(default)*: independent `U_c` (`LANE_OBS_CAPTURE`) and `U_d` (`LANE_OBS_DELAY`);
  varying `α` preserves delays of shared captured cases.
- `:one_draw`: single `U` (`LANE_OBS_CAPTURE`); returns `:never` if `U >= α`, otherwise
  inverts `delay_pmf` at `U / α`.
- `:hazard`: unit-exponential threshold (`LANE_OBS_DELAY`) against the cumulative defective
  reporting hazard `∑ -log(1 - r_j)` where `r_j = α h_j / (1 - α H(j - 1))`.

When `cutoff !== nothing`, captured cases with `entry_step + delay > cutoff` are marked
`status = :late, visible = false` (distinct from `:never`).
"""
function mark_first_report(noise::AbstractSellkeNoise,
                           entry_step::Integer,
                           α::Real,
                           delay_pmf::AbstractVector{<:Real};
                           entity_id::Integer,
                           episode_id::Integer = 1,
                           attempt::Integer = 1,
                           tail_prob::Real = 0.0,
                           cutoff::Union{Nothing, Integer} = nothing,
                           method::Symbol = :two_draw)::FirstReportMark
    αf, h, tp = _validate_first_report_params(α, delay_pmf, tail_prob)
    att = Int(attempt)
    att >= 1 || throw(ArgumentError("attempt must be >= 1; got $attempt."))
    ep_id = Int64(episode_id)
    ep_id >= 0 || throw(ArgumentError("episode_id must be >= 0; got $episode_id."))
    eid_u64 = _obs_u64_id(entity_id)
    sub_u64 = UInt64(ep_id)
    ent = Int(entry_step)

    captured = false
    delay::Union{Nothing, Int} = nothing

    if method === :two_draw
        u_c = draw_uniform(noise, LANE_OBS_CAPTURE, eid_u64, sub_u64, att)
        if αf > 0.0 && u_c < αf
            captured = true
            u_d = draw_uniform(noise, LANE_OBS_DELAY, eid_u64, sub_u64, att)
            delay = _invert_discrete_delay(h, tp, u_d)
        end
    elseif method === :one_draw
        u = draw_uniform(noise, LANE_OBS_CAPTURE, eid_u64, sub_u64, att)
        if αf > 0.0 && u < αf
            captured = true
            u_cond = clamp(u / αf, 0.0, 1.0)
            delay = _invert_discrete_delay(h, tp, u_cond)
        end
    elseif method === :hazard
        if αf > 0.0
            e_thresh = draw_exp(noise, LANE_OBS_DELAY, eid_u64, sub_u64, att)
            # Track the final positive support atom so α == 1.0 guarantees capture despite float rounding (E13)
            last_pos_idx = 0
            if tp == 0.0
                @inbounds for i in length(h):-1:1
                    if h[i] > 0.0
                        last_pos_idx = i
                        break
                    end
                end
            end
            cum_h = 0.0
            H_prev = 0.0
            @inbounds for i in eachindex(h)
                surv_prev = 1.0 - αf * H_prev
                surv_prev <= 0.0 && break
                p_i = αf * h[i]
                if p_i > 0.0
                    if αf == 1.0 && tp == 0.0 && i == last_pos_idx
                        captured = true
                        delay = i - 1
                        break
                    end
                    r_i = p_i / surv_prev
                    if r_i >= 1.0
                        captured = true
                        delay = i - 1
                        break
                    end
                    cum_h += -log1p(-r_i)
                    if cum_h >= e_thresh
                        captured = true
                        delay = i - 1
                        break
                    end
                end
                H_prev += h[i]
            end
            if !captured && tp > 0.0
                if αf == 1.0
                    captured = true
                    delay = nothing
                else
                    surv_prev = 1.0 - αf * H_prev
                    if surv_prev > 0.0
                        r_tail = (αf * tp) / surv_prev
                        if r_tail >= 1.0
                            captured = true
                            delay = nothing
                        elseif r_tail > 0.0
                            cum_h += -log1p(-r_tail)
                            if cum_h >= e_thresh
                                captured = true
                                delay = nothing
                            end
                        end
                    end
                end
            end
        end
    else
        throw(ArgumentError("Unsupported mark_first_report method `:$method`; expected `:two_draw`, `:one_draw`, or `:hazard`."))
    end

    if !captured
        return FirstReportMark(false, nothing, nothing, false, :never, method)
    elseif delay === nothing
        return FirstReportMark(true, nothing, nothing, false, :tail, method)
    end
    rep_step = ent + delay
    if cutoff === nothing || rep_step <= Int(cutoff)
        return FirstReportMark(true, delay, rep_step, true, :reported, method)
    else
        return FirstReportMark(true, delay, rep_step, false, :late, method)
    end
end

"""
    mark_first_report_hazard(noise::AbstractSellkeNoise, entry_step::Integer,
                             r_hazards::AbstractVector{<:Real};
                             entity_id::Integer, episode_id::Integer = 1,
                             attempt::Integer = 1,
                             cutoff::Union{Nothing, Integer} = nothing) -> FirstReportMark

Generate a first-report mark directly from conditional per-lag reporting probabilities
`r_hazards[d + 1] ∈ [0, 1]` (probability of being reported at lag `d` conditional on
still being unreported prior to lag `d`), using a fresh unit-exponential threshold on
`LANE_OBS_DELAY`. Useful when time-varying staffing alters the hazard of pending reports.
"""
function mark_first_report_hazard(noise::AbstractSellkeNoise,
                                  entry_step::Integer,
                                  r_hazards::AbstractVector{<:Real};
                                  entity_id::Integer,
                                  episode_id::Integer = 1,
                                  attempt::Integer = 1,
                                  cutoff::Union{Nothing, Integer} = nothing)::FirstReportMark
    att = Int(attempt)
    att >= 1 || throw(ArgumentError("attempt must be >= 1; got $attempt."))
    ep_id = Int64(episode_id)
    ep_id >= 0 || throw(ArgumentError("episode_id must be >= 0; got $episode_id."))
    eid_u64 = _obs_u64_id(entity_id)
    sub_u64 = UInt64(ep_id)
    ent = Int(entry_step)

    # Validate all hazards upfront (safe for arbitrary AbstractVector axes, E01)
    r_vec = Vector{Float64}(undef, length(r_hazards))
    for (idx, raw_r) in enumerate(r_hazards)
        ri = Float64(raw_r)
        (isfinite(ri) && 0.0 <= ri <= 1.0) ||
            throw(DomainError(raw_r, "r_hazards entries must lie in [0, 1]; got $raw_r."))
        @inbounds r_vec[idx] = ri
    end

    e_thresh = draw_exp(noise, LANE_OBS_DELAY, eid_u64, sub_u64, att)
    cum_h = 0.0
    @inbounds for i in eachindex(r_vec)
        ri = r_vec[i]
        ri == 0.0 && continue
        if ri == 1.0
            d = i - 1
            rep_step = ent + d
            vis = (cutoff === nothing || rep_step <= Int(cutoff))
            return FirstReportMark(true, d, rep_step, vis, vis ? :reported : :late, :hazard)
        end
        cum_h += -log1p(-ri)
        if cum_h >= e_thresh
            d = i - 1
            rep_step = ent + d
            vis = (cutoff === nothing || rep_step <= Int(cutoff))
            return FirstReportMark(true, d, rep_step, vis, vis ? :reported : :late, :hazard)
        end
    end
    return FirstReportMark(false, nothing, nothing, false, :never, :hazard)
end

"""
    CohortFirstReportAllocation

Result of `allocate_first_reports` storing exact multinomial first-report counts for a
cohort of `n_entrants` individuals entering at `cohort_step`:
- `lag_counts`: counts reported at lags `0, 1, ..., D`
- `tail_count`: count falling into the explicit truncation tail (`tail_prob`)
- `never_count`: count never captured (`1 - α`)
- `visible_counts`: lags with `cohort_step + d <= cutoff` (equal to `lag_counts` when `cutoff === nothing`)
- `late_count`: finite-lag captured counts with `cohort_step + d > cutoff`

Guarantees exact conservation: `sum(lag_counts) + tail_count + never_count == n_entrants`
and `sum(visible_counts) + late_count == sum(lag_counts)`.
"""
struct CohortFirstReportAllocation
    cohort_step::Int
    n_entrants::Int
    lag_counts::Vector{Int}
    tail_count::Int
    never_count::Int
    cutoff::Union{Nothing, Int}
    visible_counts::Vector{Int}
    late_count::Int
end

function Base.show(io::IO, a::CohortFirstReportAllocation)
    print(io, "CohortFirstReportAllocation(cohort_step=", a.cohort_step,
          ", n_entrants=", a.n_entrants,
          ", captured=", sum(a.lag_counts) + a.tail_count,
          ", never=", a.never_count,
          ", cutoff=", a.cutoff, ")")
end

@inline function _sample_keyed_binomial(noise::AbstractSellkeNoise, lane::UInt64,
                                        entity_u64::UInt64, sub_u64::UInt64,
                                        step::Int, n::Int, p::Float64)::Int
    (n == 0 || p <= 0.0) && return 0
    p >= 1.0 && return n
    u = draw_uniform(noise, lane, entity_u64, sub_u64, step)
    return Int(Distributions.quantile(Distributions.Binomial(n, p), u))
end

"""
    allocate_first_reports(noise::AbstractSellkeNoise, cohort_step::Integer,
                           n_entrants::Integer, α::Real,
                           delay_pmf::AbstractVector{<:Real};
                           stream_id::Integer = 1, attempt::Integer = 1,
                           tail_prob::Real = 0.0,
                           cutoff::Union{Nothing, Integer} = nothing) -> CohortFirstReportAllocation

Draw an exact multinomial first-report allocation for a cohort of `n_entrants` cases
entering at `cohort_step`:

    (Z_0, ..., Z_D, Z_tail, Z_∞) | C_k ~ Multinomial(C_k; α h_0, ..., α h_D, α tail_prob, 1 - α)

using sequential conditional-binomial inverse-CDF sampling keyed deterministically on
`(LANE_OBS_DELAY, cohort_step, stream_id, attempt)`. Row-order invariant, thread-invariant,
conserves total cohort size exactly, and induces the exact negative conditional covariance
`-C_k p_d p_e` between distinct cells.
"""
function allocate_first_reports(noise::AbstractSellkeNoise,
                                cohort_step::Integer,
                                n_entrants::Integer,
                                α::Real,
                                delay_pmf::AbstractVector{<:Real};
                                stream_id::Integer = 1,
                                attempt::Integer = 1,
                                tail_prob::Real = 0.0,
                                cutoff::Union{Nothing, Integer} = nothing)::CohortFirstReportAllocation
    n = Int(n_entrants)
    n >= 0 || throw(DomainError(n_entrants, "n_entrants must be >= 0; got $n_entrants."))
    αf, h, tp = _validate_first_report_params(α, delay_pmf, tail_prob)
    cohort_u64 = _obs_u64_id(cohort_step)
    sub_u64 = _pack_obs_stream_attempt(stream_id, attempt)
    cs = Int(cohort_step)
    L = length(h)

    lag_counts = zeros(Int, L)
    rem = n
    rem_prob = 1.0
    last_pos_lag = 0
    if αf == 1.0 && tp == 0.0
        @inbounds for j in L:-1:1
            if h[j] > 0.0
                last_pos_lag = j
                break
            end
        end
    end
    @inbounds for j in 1:L
        p_j = αf * h[j]
        if rem > 0 && p_j > 0.0
            if αf == 1.0 && tp == 0.0 && j == last_pos_lag
                lag_counts[j] = rem
                rem = 0
            elseif rem_prob > 0.0
                p_cond = clamp(p_j / rem_prob, 0.0, 1.0)
                z_j = _sample_keyed_binomial(noise, LANE_OBS_DELAY, cohort_u64, sub_u64, j, rem, p_cond)
                lag_counts[j] = z_j
                rem -= z_j
            end
        end
        rem_prob = max(0.0, rem_prob - p_j)
    end

    tail_count = 0
    if tp > 0.0
        p_tail = αf * tp
        if rem > 0 && p_tail > 0.0
            if αf == 1.0
                tail_count = rem
                rem = 0
            elseif rem_prob > 0.0
                p_cond = clamp(p_tail / rem_prob, 0.0, 1.0)
                tail_count = _sample_keyed_binomial(noise, LANE_OBS_DELAY, cohort_u64, sub_u64, L + 1, rem, p_cond)
                rem -= tail_count
            end
        end
        rem_prob = max(0.0, rem_prob - p_tail)
    end
    never_count = rem

    cut = cutoff === nothing ? nothing : Int(cutoff)
    if cut === nothing
        visible_counts = copy(lag_counts)
        late_count = 0
    else
        visible_counts = zeros(Int, L)
        late_count = 0
        @inbounds for j in 1:L
            if cs + (j - 1) <= cut
                visible_counts[j] = lag_counts[j]
            else
                late_count += lag_counts[j]
            end
        end
    end

    return CohortFirstReportAllocation(cs, n, lag_counts, tail_count, never_count,
                                       cut, visible_counts, late_count)
end

"""
    aggregate_report_totals(allocs::AbstractVector{CohortFirstReportAllocation},
                            steps::AbstractUnitRange{<:Integer};
                            visible_only::Bool = true) -> Vector{Int}

Sum cohort first-report allocations onto calendar report steps `t ∈ steps` where
`t = alloc.cohort_step + lag`. When `visible_only = true` (default), sums `visible_counts`
(respecting each allocation's `cutoff`); when `false`, sums all finite-lag `lag_counts`.
"""
function aggregate_report_totals(allocs::AbstractVector{CohortFirstReportAllocation},
                                 steps::AbstractUnitRange{<:Integer};
                                 visible_only::Bool = true)::Vector{Int}
    t_lo = Int(first(steps))
    t_hi = Int(last(steps))
    totals = zeros(Int, length(steps))
    for alloc in allocs
        cs = alloc.cohort_step
        cnts = visible_only ? alloc.visible_counts : alloc.lag_counts
        @inbounds for j in eachindex(cnts)
            t_rep = cs + (j - 1)
            if t_lo <= t_rep <= t_hi
                totals[t_rep - t_lo + 1] += cnts[j]
            end
        end
    end
    return totals
end
