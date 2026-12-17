module SellkeReproductiveNumbersExt

using Sellke
using ReproductiveNumbers

function _validate_ngm_support(prob::Sellke.SellkeProblem, fname::String)
    rep = prob.report
    sc = rep.structural
    ad = sc.adapted
    if Sellke._has_problem_flow(prob)
        throw(ArgumentError("`$fname(prob::SellkeProblem)` cannot evaluate the Markovian next-generation matrix on a `@flow` / `ContinuousFlow` model (whose Catalyst rates are placeholders multiplied by the continuous flow)."))
    end
    if Sellke._has_problem_interventions(prob)
        throw(ArgumentError("`$fname(prob::SellkeProblem)` does not support time-scheduled `interventions`; evaluate at a fixed epoch by clearing via `remake(prob; interventions = nothing)`."))
    end
    if !ad.is_autonomous || any(rx -> rx.time_dependent, ad.reactions)
        throw(ArgumentError("`$fname(prob::SellkeProblem)` requires a time-autonomous model (no explicit `t`-dependent reaction rates)."))
    end
    if Sellke._has_infectivity_kernels(ad)
        throw(ArgumentError("`$fname(prob::SellkeProblem)` cannot evaluate the Markovian next-generation matrix on a model with age-of-infection `@infectivity` kernels."))
    end
    if Sellke._has_susceptibility_kernels(ad)
        throw(ArgumentError("`$fname(prob::SellkeProblem)` cannot evaluate the Markovian next-generation matrix on a model with `@susceptibility` waning immunity kernels."))
    end
    if !isempty(Sellke._compile_driven_thresholds(rep))
        throw(ArgumentError("`$fname(prob::SellkeProblem)` cannot evaluate the Markovian next-generation matrix on a model with non-Exp(1) `[threshold = ...]` driven clocks."))
    end
    # Verify non-exponential autonomous exits are exact in prob.system's Markovian surrogate
    auto_exits = Sellke._get_cached_auto_exits_vec(rep)
    meta_idx = Sellke._build_auto_spec_indices(ad)
    p_sym_ngm = Sellke._param_symbol_dict(ad, rep.param_values)
    for (u_idx, spec) in enumerate(auto_exits)
        spec === nothing && continue
        u_sym = ad.species_names[u_idx]
        # Reject any @branch whose weights all evaluate to <= 0 (yields 0/0 = NaN in prob.system),
        # even when a separate external exponential exit compiles the compartment to `:markov`!
        bspec_u = get(meta_idx.branch_by_src, u_sym, nothing)
        if bspec_u !== nothing
            all_w_zero = true
            for wfn in bspec_u.weight_fns
                wv = try Float64(wfn isa Number ? wfn : wfn(p_sym_ngm)) catch; NaN end
                if !isfinite(wv) || wv > 0.0
                    all_w_zero = false
                    break
                end
            end
            if all_w_zero
                throw(ArgumentError("`$fname(prob::SellkeProblem)`: `@branch` on `$u_sym` has all zero branch weights, yielding an undefined (`0/0`) Markovian surrogate in `prob.system`."))
            end
        end
        # Verify any active outgoing reaction from u_idx that Sellke dropped (e.g. zero-weight @branch
        # or infinite-scale/Dirac(Inf) exit override) also has zero Catalyst rate in prob.system.
        kept_rxs = Set{Int}()
        for r in spec.rx_idxs; push!(kept_rxs, r); end
        for r in spec.branch_rx_idxs; push!(kept_rxs, r); end
        for r in spec.ext_rx_idxs; push!(kept_rxs, r); end
        check_rxs = isempty(spec.zero_branch_rx_idxs) ? rep.active_reactions :
                    union(rep.active_reactions, spec.zero_branch_rx_idxs)
        for r_idx in check_rxs
            sc.reaction_sources[r_idx] == u_idx || continue
            r_idx in kept_rxs && continue
            cat_rate = Base.@lock Sellke._SYMBOLICS_LOCK begin
                Sellke._extract_const_float(
                    Sellke.Symbolics.substitute(sc.per_capita_hazards[r_idx], rep.param_values)
                )
            end
            if cat_rate === nothing || cat_rate != 0.0
                throw(ArgumentError("`$fname(prob::SellkeProblem)`: Catalyst reaction rate ($cat_rate) on `$u_sym` is non-zero for an exit suppressed by Sellke metadata (zero-weight `@branch` or infinite dwell); align the Catalyst rate to 0 or use a matched `ReactionSystem`."))
            end
        end
        if spec.policy === :markov
            for k in eachindex(spec.rx_idxs)
                exp_rate = spec.rates[k]
                cat_rate = Base.@lock Sellke._SYMBOLICS_LOCK begin
                    Sellke._extract_const_float(
                        Sellke.Symbolics.substitute(sc.per_capita_hazards[spec.rx_idxs[k]], rep.param_values)
                    )
                end
                if cat_rate === nothing || !(exp_rate > 0.0 ? isapprox(cat_rate, exp_rate; rtol = 1e-6, atol = 0.0) : (cat_rate == 0.0))
                    throw(ArgumentError("`$fname(prob::SellkeProblem)`: Catalyst reaction rate ($cat_rate) on `$u_sym` does not match the attached Sellke dwell mean rate ($exp_rate) (e.g. via `with_sellke`); declare the dwell in `@sellke_network` or pass a matched `ReactionSystem`."))
                end
            end
            continue
        end
        spec.policy === :absorbing && continue
        if spec.has_time_dep
            throw(ArgumentError("`$fname(prob::SellkeProblem)` does not support entry-time-dependent `~ Dist(t)` passage times on `$u_sym`."))
        end
        if spec.policy === :competing
            if length(spec.dists) > 1 && any(d -> !(d isa Sellke.Distributions.Exponential), spec.dists)
                throw(ArgumentError("`$fname(prob::SellkeProblem)` cannot use the naive independent-rate surrogate for multi-exit non-exponential `CompetingRisks` on `$u_sym`; compute matched rates via `Sellke.surrogate_rates_competing`."))
            end
            for k in eachindex(spec.dists)
                m_d = Sellke._dist_mean_safe(spec.dists[k])
                (isfinite(m_d) && m_d > 0.0) ||
                    throw(ArgumentError("`$fname(prob::SellkeProblem)` requires finite positive mean sojourn on `$u_sym`; got mean=$m_d."))
                exp_rate = inv(m_d)
                cat_rate = Base.@lock Sellke._SYMBOLICS_LOCK begin
                    Sellke._extract_const_float(
                        Sellke.Symbolics.substitute(sc.per_capita_hazards[spec.rx_idxs[k]], rep.param_values)
                    )
                end
                if cat_rate === nothing || !(exp_rate > 0.0 ? isapprox(cat_rate, exp_rate; rtol = 1e-6, atol = 0.0) : (cat_rate == 0.0))
                    throw(ArgumentError("`$fname(prob::SellkeProblem)`: Catalyst reaction rate ($cat_rate) on `$u_sym` does not match the attached Sellke dwell mean rate ($exp_rate) (e.g. via `with_sellke`); declare the dwell in `@sellke_network` or pass a matched `ReactionSystem`."))
                end
            end
        elseif spec.policy === :branching
            mean_soj = 0.0
            for k in eachindex(spec.branch_dists)
                mk = Sellke._dist_mean_safe(spec.branch_dists[k])
                (isfinite(mk) && mk >= 0.0) ||
                    throw(ArgumentError("`$fname(prob::SellkeProblem)` requires finite mean branch sojourn on `$u_sym`."))
                mean_soj += spec.branch_probs[k] * mk
            end
            mean_soj > 0.0 ||
                throw(ArgumentError("`$fname(prob::SellkeProblem)` requires strictly positive mean sojourn on `$u_sym`."))
            for k in eachindex(spec.branch_rx_idxs)
                exp_rate = spec.branch_probs[k] / mean_soj
                cat_rate = Base.@lock Sellke._SYMBOLICS_LOCK begin
                    Sellke._extract_const_float(
                        Sellke.Symbolics.substitute(sc.per_capita_hazards[spec.branch_rx_idxs[k]], rep.param_values)
                    )
                end
                if cat_rate === nothing || !(exp_rate > 0.0 ? isapprox(cat_rate, exp_rate; rtol = 1e-6, atol = 0.0) : (cat_rate == 0.0))
                    throw(ArgumentError("`$fname(prob::SellkeProblem)`: Catalyst branch rate ($cat_rate) on `$u_sym` does not match the attached `@branch` surrogate rate ($exp_rate)."))
                end
            end
        elseif spec.policy === :composite
            throw(ArgumentError("`$fname(prob::SellkeProblem)` cannot use the naive surrogate for composite `@branch` + external competing exits on `$u_sym`."))
        end
    end
    sus_dists, inf_dists = Sellke._get_cached_het_dists(rep)
    for (i, d) in enumerate(sus_dists)
        d === nothing && continue
        m = Sellke._dist_mean_safe(d)
        if !isfinite(m) || !isapprox(m, 1.0; rtol = 1e-9, atol = 1e-12)
            throw(ArgumentError("`$fname(prob::SellkeProblem)` requires unit-mean `[susceptibility]` heterogeneity on `$(ad.species_names[i])` (got mean=$m); normalize the distribution to mean 1."))
        end
    end
    for (i, d) in enumerate(inf_dists)
        d === nothing && continue
        m = Sellke._dist_mean_safe(d)
        if !isfinite(m) || !isapprox(m, 1.0; rtol = 1e-9, atol = 1e-12)
            throw(ArgumentError("`$fname(prob::SellkeProblem)` requires unit-mean `[infectivity]` heterogeneity on `$(ad.species_names[i])` (got mean=$m); normalize the distribution to mean 1."))
        end
    end
    return nothing
end

"""
    ReproductiveNumbers.next_generation_matrix(prob::Sellke.SellkeProblem, args...; kwargs...)

Compute the next-generation matrix for the Markovian surrogate `Catalyst.ReactionSystem`
underlying `prob`.

Note (ADR-001): For `@sellke_network` models with single exits or `@branch`
(`BranchingSojourn`), the lowered Markovian surrogate matches both embedded routing
and mean sojourn so `R_0` is exact whenever within-compartment infectivity is constant.
For non-exponential `CompetingRisks` or age-dependent infectivity, verify surrogate
rates via `Sellke.surrogate_rates_competing`.
"""
function ReproductiveNumbers.next_generation_matrix(prob::Sellke.SellkeProblem, args...; kwargs...)
    _validate_ngm_support(prob, "next_generation_matrix")
    return ReproductiveNumbers.next_generation_matrix(prob.system, args...; kwargs...)
end

"""
    ReproductiveNumbers.basic_reproduction_number(prob::Sellke.SellkeProblem, args...; kwargs...)

Compute `R_0` for a `SellkeProblem` via `ReproductiveNumbers.jl` on its moment-and-routing-matched
Markovian surrogate `ReactionSystem`.
"""
function ReproductiveNumbers.basic_reproduction_number(prob::Sellke.SellkeProblem, args...; kwargs...)
    _validate_ngm_support(prob, "basic_reproduction_number")
    return ReproductiveNumbers.basic_reproduction_number(prob.system, args...; kwargs...)
end

end # module SellkeReproductiveNumbersExt
