# ===========================================================================
# Global Sensitivity Analysis (Epistemic–Aleatoric Sobol') & Coupled Counterfactuals
# ===========================================================================
#
# Exploits `SellkeNoise` and `SplitSellkeNoise` lane orthogonality to provide:
#   1. `sellke_sobol` — Janon/Jansen Pick-Freeze Sobol' sensitivity indices across
#      epistemic parameters AND individual Philox stochastic lanes, plus exact
#      total epistemic vs. aleatoric variance decomposition (Kouye et al. 2025/2026).
#   2. `compare_interventions` — Prospective coupled counterfactual policy analysis
#      with empirical correlation and Variance Reduction Factor (VRF) diagnostics
#      (Bootsma & van Boven / Di Lauro et al. 2026).
#   3. `retrospective_counterfactual` — Residual-audited, InitialHistory-conditioned
#      retrospective counterfactual trajectories from a specific observed outbreak.

"""
    SellkeSobolResult

Result of [`sellke_sobol`](@ref) epistemic–aleatoric global sensitivity analysis:
- `factors`: ordered factor names (`Symbol`, epistemic params followed by stochastic lanes)
- `kinds`: `:epistemic` or `:aleatoric` for each factor
- `S1`: Janon first-order Sobol' index `Var(E[Y | X_j]) / Var(Y)` per factor
- `ST`: Jansen total-order Sobol' index `E[Var(Y | X_{~j})] / Var(Y)` per factor
- `S1_ci`, `ST_ci`: bootstrap 95% confidence intervals `(lo, hi)` per factor
- `epistemic_share`: aggregate epistemic first-order share `Var_θ(E[Y | θ]) / Var(Y)`
- `aleatoric_share`: aggregate aleatoric total share `E_θ[Var(Y | θ)] / Var(Y)`
- `epistemic_ci`, `aleatoric_ci`: bootstrap 95% CIs on aggregate shares
- `total_mean`, `total_var`: sample mean and variance of `Y`
- `n_samples`: base Pick-Freeze sample size `N_b`
- `n_evals`: total model evaluations performed
"""
struct SellkeSobolResult
    factors::Vector{Symbol}
    kinds::Vector{Symbol}
    S1::Vector{Float64}
    ST::Vector{Float64}
    S1_ci::Vector{Tuple{Float64, Float64}}
    ST_ci::Vector{Tuple{Float64, Float64}}
    epistemic_share::Float64
    aleatoric_share::Float64
    epistemic_ci::Tuple{Float64, Float64}
    aleatoric_ci::Tuple{Float64, Float64}
    total_mean::Float64
    total_var::Float64
    n_samples::Int
    n_evals::Int
end

function Base.show(io::IO, r::SellkeSobolResult)
    println(io, "SellkeSobolResult (N_base=$(r.n_samples), evals=$(r.n_evals), mean=$(round(r.total_mean; digits=4)), var=$(round(r.total_var; digits=4)))")
    println(io, "  Aggregate Epistemic Share : $(round(r.epistemic_share; digits=4))  (95% CI: [$(round(r.epistemic_ci[1]; digits=4)), $(round(r.epistemic_ci[2]; digits=4))])")
    println(io, "  Aggregate Aleatoric Share : $(round(r.aleatoric_share; digits=4))  (95% CI: [$(round(r.aleatoric_ci[1]; digits=4)), $(round(r.aleatoric_ci[2]; digits=4))])")
    println(io, "  Factor Decomposition:")
    for i in eachindex(r.factors)
        println(io, "    $(rpad(string(r.factors[i]), 14)) [$(rpad(string(r.kinds[i]), 9))]  S1 = $(lpad(string(round(r.S1[i]; digits=4)), 7))   ST = $(lpad(string(round(r.ST[i]; digits=4)), 7))")
    end
end

@inline function _janon_s1(y_share::AbstractVector{Float64}, y_ab::AbstractVector{Float64})::Float64
    n = length(y_share)
    # R25-M37 / R26-M17 / R26-M18: Scale by max_abs via direct division (subnormal-safe) and propagate NaN
    s_max = 0.0
    @inbounds for i in 1:n
        a = abs(y_share[i]); b = abs(y_ab[i])
        (isnan(a) || isnan(b)) && return NaN
        a > s_max && (s_max = a)
        b > s_max && (s_max = b)
    end
    (s_max == 0.0 || !isfinite(s_max)) && return isfinite(s_max) ? 0.0 : NaN
    m = 0.0
    @inbounds for i in 1:n
        m += y_share[i] / s_max + y_ab[i] / s_max
    end
    m /= (2.0 * n)
    num = 0.0
    den = 0.0
    @inbounds for i in 1:n
        a = y_share[i] / s_max - m
        b = y_ab[i] / s_max - m
        num += a * b
        den += 0.5 * (a * a + b * b)
    end
    return den > 0.0 ? num / den : 0.0
end

@inline function _jansen_st(y_ref::AbstractVector{Float64}, y_ab::AbstractVector{Float64},
                            total_var::Float64)::Float64
    isnan(total_var) && return NaN
    if !(total_var > 0.0)
        return (any(isnan, y_ref) || any(isnan, y_ab)) ? NaN : 0.0
    end
    n = length(y_ref)
    acc = 0.0
    @inbounds for i in 1:n
        d = y_ref[i] - y_ab[i]
        acc += d * d
    end
    return (acc / (2.0 * n)) / total_var
end

function _auto_sobol_lanes(prob::SellkeProblem)::Vector{Symbol}
    sc = prob.report.structural
    ad = sc.adapted
    lanes = Symbol[:thresholds, :dwell]
    auto_specs = compile_autonomous_exits(prob.report)
    plan = _get_cached_driven_plan(prob.report, prob.exit_grouping)
    if any(sp -> length(sp.dists) > 1 || sp.policy === :branching || !isempty(sp.branch_probs), values(auto_specs)) ||
       any(g -> length(g.outcome_nets) > 1 || any(rxs -> length(rxs) > 1, g.outcome_rx_groups), plan.groups)
        push!(lanes, :branch)
    end
    if !isempty(plan.entry_rxs) || prob.report.level === :rtc
        push!(lanes, :channel)
    end
    if prob.initial_condition !== :fresh && !(prob.initial_condition isa InitialHistory)
        push!(lanes, :init)
    end
    if any(s -> (sp = _species_spec(ad, s); sp !== nothing && sp.susceptibility !== nothing), sc.driven)
        push!(lanes, :het_sus)
    end
    if any(s -> (sp = _species_spec(ad, s); sp !== nothing && sp.infectivity !== nothing), sc.autonomous) ||
       any(s -> (sp = _species_spec(ad, s); sp !== nothing && sp.infectivity !== nothing), sc.driven)
        push!(lanes, :het_inf)
    end
    if _has_problem_interventions(prob)
        ivs = _resolve_problem_interventions(prob, ScheduledIntervention[])
        if any(iv -> iv.carry_autonomous, ivs)
            push!(lanes, :carry)
        end
        if any(iv -> !isempty(iv.state_pulses), ivs)
            push!(lanes, :pulse)
        end
    end
    return lanes
end

function _select_coupled_alg(prob::SellkeProblem, alg)
    !(alg isa SellkeAuto) && return alg
    # For well-mixed :counts problems without flows/interventions/kernels/het_sus/thresh,
    # SellkeOrderStat gives pathwise monotone (comonotonic order-statistic) coupling!
    if !_has_problem_flow(prob) && !_has_problem_interventions(prob) &&
       !_has_infectivity_kernels(prob.report.structural.adapted) &&
       !_has_susceptibility_kernels(prob.report.structural.adapted) &&
       prob.report.structural.adapted.is_autonomous &&
       prob.equivalence === :counts &&
       (prob.report.level === :final_size || prob.report.level === :trajectory)
        sc = prob.report.structural
        ad = sc.adapted
        has_het_driven = any(s -> (sp = _species_spec(ad, s); sp !== nothing && (sp.susceptibility !== nothing || sp.infectivity !== nothing)), sc.driven)
        has_thresh = !isempty(_compile_driven_thresholds(prob.report))
        if !has_het_driven && !has_thresh
            return SellkeOrderStat()
        end
    end
    return _select_auto_alg(prob)
end

"""
    sellke_sobol(prob::SellkeProblem, param_priors, summary_fn;
                 alg = SellkeAuto(), n_samples = 256, lanes = :auto,
                 seed = 1, bootstrap = 200, kwargs...) -> SellkeSobolResult

Epistemic–aleatoric global sensitivity analysis using Pick-Freeze Janon/Jansen Sobol'
estimators over both epistemic parameter priors (`param_priors`, e.g.
`[:β => Uniform(0.2, 0.5), :γ => Uniform(0.08, 0.15)]`) and individual Philox
stochastic lanes (`lanes = :auto` or e.g. `[:thresholds, :dwell, :branch, :het_sus]`).

Also computes the exact aggregate law-of-total-variance decomposition:
- `epistemic_share = Var_θ(E[Y | θ]) / Var(Y)`
- `aleatoric_share = E_θ[Var(Y | θ)] / Var(Y)`
"""
function sellke_sobol(prob::SellkeProblem,
                      param_priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                      summary_fn;
                      alg = SellkeAuto(),
                      n_samples::Integer = 256,
                      lanes = :auto,
                      seed::Integer = 1,
                      bootstrap::Integer = 200,
                      kwargs...)::SellkeSobolResult
    Nb = Int(n_samples)
    Nb >= 16 || throw(ArgumentError("sellke_sobol requires n_samples >= 16; got $Nb."))
    n_boot = max(0, Int(bootstrap))

    lane_list = if lanes === :auto
        _auto_sobol_lanes(prob)
    elseif lanes isa Symbol
        Symbol[lanes]
    else
        Symbol[Symbol(l) for l in lanes]
    end
    seen_mask = UInt64(0)
    for l in lane_list
        haskey(SELLKE_LANE_GROUPS, l) ||
            throw(ArgumentError("Unknown lane group `:$l` in sellke_sobol."))
        ml = _lanes_to_mask(l)
        if (seen_mask & ml) != UInt64(0)
            throw(ArgumentError("sellke_sobol lane groups must be pairwise disjoint; `:$l` overlaps an earlier lane group in $lane_list."))
        end
        seen_mask |= ml
    end

    n_p = length(param_priors)
    p_names = Symbol[first(pr) for pr in param_priors]
    allunique(p_names) ||
        throw(ArgumentError("sellke_sobol `param_priors` contains duplicate parameter names: $p_names."))
    p_dists = UnivariateDistribution[last(pr) for pr in param_priors]
    n_l = length(lane_list)
    n_factors = n_p + n_l
    n_factors >= 1 || throw(ArgumentError("sellke_sobol requires at least one parameter prior or stochastic lane."))

    resolved_alg = _select_coupled_alg(prob, alg)

    # Generate independent parameter matrices A, B (Nb × n_p) via deterministic Philox
    seed_a = seed % UInt64
    seed_b = ((seed % UInt64) * 0x9e3779b97f4a7c15) ⊻ 0xbf58476d1ce4e5b9
    seed_b == seed_a && (seed_b += UInt64(1))
    seed_pA = seed_a ⊻ 0x94d049bb133111eb
    seed_pB = seed_b ⊻ 0x2545f4914f6cdd1d

    θA = Matrix{Float64}(undef, Nb, n_p)
    θB = Matrix{Float64}(undef, Nb, n_p)
    for i in 1:Nb
        nA = SellkeNoise(seed_pA, i)
        nB = SellkeNoise(seed_pB, i)
        for j in 1:n_p
            θA[i, j] = _safe_quantile(p_dists[j], draw_uniform(nA, UInt64(1), j, 0, 1))
            θB[i, j] = _safe_quantile(p_dists[j], draw_uniform(nB, UInt64(1), j, 0, 1))
        end
    end

    if haskey(kwargs, :noise) || haskey(kwargs, :seed) || haskey(kwargs, :replicate)
        throw(ArgumentError("`sellke_sobol` controls noise tapes internally via Philox4x64 lane splitting; do not pass `noise`, `seed`, or `replicate` in forwarded solver kwargs."))
    end

    @inline function eval_run(p_row::Vector{Pair{Symbol, Float64}}, noise_tape::AbstractSellkeNoise)::Float64
        pr = isempty(p_row) ? prob : SciMLBase.remake(prob; p = p_row)
        sol = SciMLBase.solve(pr, resolved_alg; noise = noise_tape, kwargs...)
        if sol.retcode !== SciMLBase.ReturnCode.Success
            throw(ErrorException("sellke_sobol: simulation terminated early with retcode $(sol.retcode); increase `maxevents`."))
        end
        return Float64(summary_fn(sol))
    end

    yA = Vector{Float64}(undef, Nb)
    yB = Vector{Float64}(undef, Nb)
    y_swap = Vector{Float64}(undef, Nb) # f(θ_B, ω_A) for exact epistemic/aleatoric split
    yAB = [Vector{Float64}(undef, Nb) for _ in 1:n_factors]

    p_buf = Vector{Pair{Symbol, Float64}}(undef, n_p)
    n_evals = 0

    for i in 1:Nb
        ωA = SellkeNoise(seed_a, i)
        ωB = SellkeNoise(seed_b, i)

        for j in 1:n_p
            p_buf[j] = p_names[j] => θA[i, j]
        end
        yA[i] = eval_run(p_buf, ωA); n_evals += 1

        # Swap each stochastic lane L from ωA -> ωB while keeping θA
        for (li, lname) in enumerate(lane_list)
            ω_ab = mix_noise(ωA, ωB; lanes = lname)
            yAB[n_p + li][i] = eval_run(p_buf, ω_ab); n_evals += 1
        end

        # Swap each epistemic parameter j from θA -> θB while keeping ωA
        for j in 1:n_p
            old_val = p_buf[j]
            p_buf[j] = p_names[j] => θB[i, j]
            yAB[j][i] = eval_run(p_buf, ωA); n_evals += 1
            p_buf[j] = old_val
        end

        # Evaluate B: (θ_B, ω_B) and aggregate epistemic swap: (θ_B, ω_A)
        for j in 1:n_p
            p_buf[j] = p_names[j] => θB[i, j]
        end
        yB[i] = eval_run(p_buf, ωB); n_evals += 1
        if n_p > 0
            y_swap[i] = eval_run(p_buf, ωA); n_evals += 1
        else
            y_swap[i] = yA[i]
        end
    end

    # R25-M37: Normalize all responses by common finite scale before pooled moments, Sobol indices & bootstrap
    y_scale = 0.0
    for v in yA; av = abs(v); av > y_scale && (y_scale = av); end
    for v in yB; av = abs(v); av > y_scale && (y_scale = av); end
    for v in y_swap; av = abs(v); av > y_scale && (y_scale = av); end
    for k in 1:n_factors
        for v in yAB[k]; av = abs(v); av > y_scale && (y_scale = av); end
    end
    if y_scale > 0.0 && isfinite(y_scale)
        yA_s = Float64[v / y_scale for v in yA]
        yB_s = Float64[v / y_scale for v in yB]
        y_swap_s = Float64[v / y_scale for v in y_swap]
        yAB_s = [Float64[v / y_scale for v in yAB[k]] for k in 1:n_factors]
    else
        y_scale = 1.0
        yA_s = yA; yB_s = yB; y_swap_s = y_swap; yAB_s = yAB
    end

    # Pooled sample mean & variance across scaled yA_s and yB_s
    y_all_s = vcat(yA_s, yB_s)
    t_mean_s = _exact_sum_f64(y_all_s) / length(y_all_s)
    t_var_s = sum((v - t_mean_s)^2 for v in y_all_s) / (length(y_all_s) - 1)
    t_mean = t_mean_s * y_scale
    t_var = t_var_s == 0.0 ? 0.0 : (t_var_s * y_scale) * y_scale

    factors = vcat(p_names, lane_list)
    kinds = vcat(fill(:epistemic, n_p), fill(:aleatoric, n_l))
    S1 = Vector{Float64}(undef, n_factors)
    ST = Vector{Float64}(undef, n_factors)
    for k in 1:n_factors
        S1[k] = _janon_s1(yB_s, yAB_s[k])
        ST[k] = _jansen_st(yA_s, yAB_s[k], t_var_s)
    end

    epistemic_share = n_p > 0 ? _janon_s1(yB_s, y_swap_s) : 0.0
    aleatoric_share = n_p > 0 ? _jansen_st(yB_s, y_swap_s, t_var_s) : 1.0

    # Bootstrap 95% confidence intervals
    S1_ci = [(S1[k], S1[k]) for k in 1:n_factors]
    ST_ci = [(ST[k], ST[k]) for k in 1:n_factors]
    epi_ci = (epistemic_share, epistemic_share)
    ale_ci = (aleatoric_share, aleatoric_share)

    if n_boot >= 20 && t_var_s > 0.0
        rng = Random.Xoshiro(seed_a ⊻ 0x7f4a7c159e3779b9)
        s1_b = Matrix{Float64}(undef, n_boot, n_factors)
        st_b = Matrix{Float64}(undef, n_boot, n_factors)
        epi_b = Vector{Float64}(undef, n_boot)
        ale_b = Vector{Float64}(undef, n_boot)
        idx_b = Vector{Int}(undef, Nb)
        ya_b = Vector{Float64}(undef, Nb)
        yb_b = Vector{Float64}(undef, Nb)
        ys_b = Vector{Float64}(undef, Nb)
        yab_b = Vector{Float64}(undef, Nb)
        for b in 1:n_boot
            for i in 1:Nb
                idx_b[i] = rand(rng, 1:Nb)
                ya_b[i] = yA_s[idx_b[i]]
                yb_b[i] = yB_s[idx_b[i]]
                ys_b[i] = y_swap_s[idx_b[i]]
            end
            mb = (sum(ya_b) + sum(yb_b)) / (2.0 * Nb)
            vb = (sum((v - mb)^2 for v in ya_b) + sum((v - mb)^2 for v in yb_b)) / (2.0 * Nb - 1.0)
            for k in 1:n_factors
                for i in 1:Nb
                    yab_b[i] = yAB_s[k][idx_b[i]]
                end
                s1_b[b, k] = _janon_s1(yb_b, yab_b)
                st_b[b, k] = _jansen_st(ya_b, yab_b, vb)
            end
            epi_b[b] = n_p > 0 ? _janon_s1(yb_b, ys_b) : 0.0
            ale_b[b] = n_p > 0 ? _jansen_st(yb_b, ys_b, vb) : 1.0
        end
        lo_i = max(1, round(Int, 0.025 * n_boot))
        hi_i = min(n_boot, round(Int, 0.975 * n_boot))
        for k in 1:n_factors
            c1 = sort(view(s1_b, :, k))
            ct = sort(view(st_b, :, k))
            S1_ci[k] = (c1[lo_i], c1[hi_i])
            ST_ci[k] = (ct[lo_i], ct[hi_i])
        end
        sort!(epi_b); sort!(ale_b)
        epi_ci = (epi_b[lo_i], epi_b[hi_i])
        ale_ci = (ale_b[lo_i], ale_b[hi_i])
    end

    return SellkeSobolResult(factors, kinds, S1, ST, S1_ci, ST_ci,
                             epistemic_share, aleatoric_share, epi_ci, ale_ci,
                             t_mean, t_var, Nb, n_evals)
end

# ---------------------------------------------------------------------------
# Prospective Coupled Counterfactuals (compare_interventions)
# ---------------------------------------------------------------------------

"""
    CounterfactualResult

Paired counterfactual comparison of `alt` minus `base` under shared `SellkeNoise` seeds:
- `mean_base`, `mean_alt`: sample means under baseline and alternative scenarios
- `mean_diff`: paired treatment effect `mean(alt - base)`
- `se_diff`: paired standard error of `mean_diff`
- `ci95_diff`: 95% confidence interval for `mean_diff`
- `corr`: empirical Pearson correlation between `base_vals` and `alt_vals`
- `vrf`: empirical Variance Reduction Factor `(var(base) + var(alt)) / var(alt - base)`
- `base_vals`, `alt_vals`, `diffs`: replicate-level values
- `n_replicates`: number of coupled pairs
"""
struct CounterfactualResult
    mean_base::Float64
    mean_alt::Float64
    mean_diff::Float64
    se_diff::Float64
    ci95_diff::Tuple{Float64, Float64}
    corr::Float64
    vrf::Float64
    base_vals::Vector{Float64}
    alt_vals::Vector{Float64}
    diffs::Vector{Float64}
    n_replicates::Int
end

function Base.show(io::IO, r::CounterfactualResult)
    println(io, "CounterfactualResult (n_replicates=$(r.n_replicates))")
    println(io, "  Baseline mean : $(round(r.mean_base; digits=4))")
    println(io, "  Alt mean      : $(round(r.mean_alt; digits=4))")
    println(io, "  Paired Δ      : $(round(r.mean_diff; digits=4)) ± $(round(r.se_diff; digits=4))  (95% CI: [$(round(r.ci95_diff[1]; digits=4)), $(round(r.ci95_diff[2]; digits=4))])")
    println(io, "  Coupling corr : $(round(r.corr; digits=4)),  Empirical VRF = $(round(r.vrf; digits=2))x")
end

function _summarize_counterfactual(base_vals::Vector{Float64}, alt_vals::Vector{Float64})::CounterfactualResult
    M = length(base_vals)
    diffs = alt_vals .- base_vals
    @inline function _cf_stats(xs::Vector{Float64})
        n = length(xs)
        if any(x -> !isfinite(x), xs)
            return (m = sum(xs) / Float64(n), m_s = NaN, scale = NaN, sd_norm = NaN, finite = false)
        end
        max_a = maximum(abs, xs)
        max_a == 0.0 && return (m = 0.0, m_s = 0.0, scale = 0.0, sd_norm = 0.0, finite = true)
        # R25-M38: Exact Shewchuk summation preserves small cancellation residuals
        s_ex = _exact_sum_f64(xs)
        m = isfinite(s_ex) ? (s_ex / Float64(n)) : ldexp(_exact_sum_f64(Float64[ldexp(x, -64) for x in xs]) / Float64(n), 64)
        m_s = m / max_a
        n <= 1 && return (m = m, m_s = m_s, scale = max_a, sd_norm = 0.0, finite = true)
        max_d = maximum(abs(x / max_a - m_s) for x in xs)
        max_d == 0.0 && return (m = m, m_s = m_s, scale = max_a, sd_norm = 0.0, finite = true)
        ss = sum(((x / max_a - m_s) / max_d)^2 for x in xs)
        sd_norm = max_d * sqrt(ss / Float64(n - 1))
        return (m = m, m_s = m_s, scale = max_a, sd_norm = sd_norm, finite = true)
    end
    @inline function _ratio_scaled(n1::Float64, s1::Float64, n2::Float64, s2::Float64)::Float64
        (n1 == 0.0 || s1 == 0.0) && return 0.0
        mn1, en1 = frexp(n1); ms1, es1 = frexp(s1)
        mn2, en2 = frexp(n2); ms2, es2 = frexp(s2)
        return ldexp((mn1 * ms1) / (mn2 * ms2), (en1 + es1) - (en2 + es2))
    end
    sb = _cf_stats(base_vals)
    sa = _cf_stats(alt_vals)
    mb = sb.m
    ma = sa.m

    md = NaN
    se = NaN
    sd_d_scale = NaN
    sd_d_norm = NaN
    if sb.finite && sa.finite
        if all(isfinite, diffs)
            sd_d = _cf_stats(diffs)
            md = sd_d.m
            sd_d_scale = sd_d.scale
            sd_d_norm = sd_d.sd_norm
            se = (sd_d_norm / sqrt(Float64(M))) * sd_d_scale
        else
            # alt_vals[i] - base_vals[i] overflowed Float64; compute stats in common normalized scale
            s_both = max(sb.scale, sa.scale)
            ds = Float64[alt_vals[i] / s_both - base_vals[i] / s_both for i in 1:M]
            md_s = sum(ds) / Float64(M)
            md = md_s * s_both
            max_dd = M > 1 ? maximum(abs(d - md_s) for d in ds) : 0.0
            sd_d_scale = s_both
            sd_d_norm = max_dd > 0.0 ? max_dd * sqrt(sum(((d - md_s) / max_dd)^2 for d in ds) / Float64(M - 1)) : 0.0
            se = (sd_d_norm / sqrt(Float64(M))) * sd_d_scale
        end
    else
        md = sum(diffs) / Float64(M)
        se = NaN
    end

    corr = if !sb.finite || !sa.finite
        NaN
    elseif M > 1 && sb.sd_norm > 0.0 && sa.sd_norm > 0.0
        db = Float64[base_vals[i] / sb.scale - sb.m_s for i in 1:M]
        da = Float64[alt_vals[i] / sa.scale - sa.m_s for i in 1:M]
        max_db = maximum(abs, db)
        max_da = maximum(abs, da)
        if max_db > 0.0 && max_da > 0.0
            sb_s = sum((x / max_db)^2 for x in db)
            sa_s = sum((x / max_da)^2 for x in da)
            cov_s = sum((db[i] / max_db) * (da[i] / max_da) for i in 1:M)
            (sb_s > 0.0 && sa_s > 0.0) ? clamp(cov_s / (sqrt(sb_s) * sqrt(sa_s)), -1.0, 1.0) : 0.0
        else
            0.0
        end
    else
        0.0
    end

    vrf = if !sb.finite || !sa.finite
        NaN
    elseif sd_d_norm > 0.0
        rb = _ratio_scaled(sb.sd_norm, sb.scale, sd_d_norm, sd_d_scale)
        ra = _ratio_scaled(sa.sd_norm, sa.scale, sd_d_norm, sd_d_scale)
        rb * rb + ra * ra
    else
        (sb.sd_norm == 0.0 && sa.sd_norm == 0.0) ? 1.0 : Inf
    end

    ci95 = (isfinite(md) && isfinite(se)) ? (md - 1.96 * se, md + 1.96 * se) : (NaN, NaN)
    return CounterfactualResult(mb, ma, md, se, ci95, corr, vrf, base_vals, alt_vals, diffs, M)
end

function _has_state_pulse_interventions(prob::SellkeProblem)::Bool
    ivs = _resolve_problem_interventions(prob, ScheduledIntervention[])
    return any(iv -> !isempty(iv.state_pulses), ivs)
end

function _with_force_per_agent(alg::SellkeHybrid)
    return SellkeHybrid(alg.inversion;
                        continuous_flow = alg.continuous_flow,
                        interventions = alg.interventions,
                        force_per_agent = true)
end

"""
    compare_interventions(prob_base::SellkeProblem, prob_alt::SellkeProblem, summary_fn;
                          alg = SellkeAuto(), n_replicates = 200, seed = 1,
                          kwargs...) -> CounterfactualResult

    compare_interventions(prob::SellkeProblem, iv_base, iv_alt, summary_fn;
                          alg = SellkeAuto(), n_replicates = 200, seed = 1,
                          kwargs...) -> CounterfactualResult

Run prospective Sellke-coupled counterfactual simulations comparing `prob_alt` against
`prob_base` under shared `SellkeNoise(seed, rep)` across `rep = 1:n_replicates`.
Automatically uses `SellkeOrderStat` when both models qualify for pathwise monotone
(comonotonic order-statistic) coupling, or entity-keyed `SellkeIndividual`/`SellkeHybrid`/`SellkeNetwork`
when interventions or structure require individual identity.
"""
function compare_interventions(prob_base::SellkeProblem, prob_alt::SellkeProblem, summary_fn;
                               alg = SellkeAuto(),
                               n_replicates::Integer = 200,
                               seed::Integer = 1,
                               kwargs...)::CounterfactualResult
    M = Int(n_replicates)
    M >= 2 || throw(ArgumentError("compare_interventions requires n_replicates >= 2; got $M."))

    alg_base = _select_coupled_alg(prob_base, alg)
    alg_alt = _select_coupled_alg(prob_alt, alg)
    # Ensure both sides use the same threshold lane (LANE_Q_ORD vs LANE_Q_IND) and entity
    # numbering for maximal monotone coupling when one side requires SellkeHybrid or StatePulse.
    has_pulse = _has_state_pulse_interventions(prob_base) || _has_state_pulse_interventions(prob_alt)
    if alg isa SellkeAuto
        if typeof(alg_base) != typeof(alg_alt)
            if alg_alt isa SellkeHybrid && (alg_base isa SellkeOrderStat || alg_base isa SellkeIndividual)
                alg_base = SellkeHybrid(alg_alt.inversion; force_per_agent = has_pulse || alg_alt.force_per_agent)
            elseif alg_base isa SellkeHybrid && (alg_alt isa SellkeOrderStat || alg_alt isa SellkeIndividual)
                alg_alt = SellkeHybrid(alg_base.inversion; force_per_agent = has_pulse || alg_base.force_per_agent)
            elseif (alg_base isa SellkeOrderStat && alg_alt isa SellkeIndividual) ||
                   (alg_base isa SellkeIndividual && alg_alt isa SellkeOrderStat)
                # R27-L15: Align threshold lane (LANE_Q_IND) so both arms share coupled individual thresholds
                alg_base = SellkeIndividual(; force_per_agent = true)
                alg_alt = SellkeIndividual(; force_per_agent = true)
            end
        end
    end
    if has_pulse
        alg_base isa SellkeHybrid && (alg_base = _with_force_per_agent(alg_base))
        alg_alt isa SellkeHybrid && (alg_alt = _with_force_per_agent(alg_alt))
    end

    if haskey(kwargs, :noise) || haskey(kwargs, :seed) || haskey(kwargs, :replicate)
        throw(ArgumentError("`compare_interventions` controls paired noise tapes internally; do not pass `noise`, `seed`, or `replicate` in forwarded solver kwargs."))
    end
    base_vals = Vector{Float64}(undef, M)
    alt_vals = Vector{Float64}(undef, M)
    for rep in 1:M
        noise = SellkeNoise(seed, rep)
        sb = SciMLBase.solve(prob_base, alg_base; noise = noise, kwargs...)
        sa = SciMLBase.solve(prob_alt, alg_alt; noise = noise, kwargs...)
        if sb.retcode !== SciMLBase.ReturnCode.Success || sa.retcode !== SciMLBase.ReturnCode.Success
            throw(ErrorException("compare_interventions: simulation terminated early (base=$(sb.retcode), alt=$(sa.retcode)); increase `maxevents`."))
        end
        base_vals[rep] = Float64(summary_fn(sb))
        alt_vals[rep] = Float64(summary_fn(sa))
    end
    return _summarize_counterfactual(base_vals, alt_vals)
end

function compare_interventions(prob::SellkeProblem, iv_base, iv_alt, summary_fn;
                               alg = SellkeAuto(),
                               n_replicates::Integer = 200,
                               seed::Integer = 1,
                               kwargs...)::CounterfactualResult
    p_base = SciMLBase.remake(prob; interventions = iv_base)
    p_alt = SciMLBase.remake(prob; interventions = iv_alt)
    return compare_interventions(p_base, p_alt, summary_fn;
                                 alg = alg, n_replicates = n_replicates,
                                 seed = seed, kwargs...)
end

# ---------------------------------------------------------------------------
# Retrospective Conditioned Counterfactuals (retrospective_counterfactual)
# ---------------------------------------------------------------------------

"""
    RetrospectiveResult

Result of [`retrospective_counterfactual`](@ref), a **history-conditioned prospective contrast**
anchored at `t_intervene` on an observed outbreak trajectory:
- `t_intervene`: intervention onset time on the observed outbreak
- `u_at_intervention`: exact species count vector at `t_intervene`
- `conditioned_ages`: reconstructed `InitialHistory` ages for active autonomous individuals
- `residuals`: optional `SellkeResidualResult` auditing realized thresholds `Q̂_i = A_i(T_i)`
- `observed_summary`: summary value of the actual observed trajectory
- `counterfactual`: `CounterfactualResult` comparing fresh Sellke-coupled post-`t_intervene`
  continuations under the alternative vs. baseline policy given `(u_at_intervention, conditioned_ages)`
  (i.e. expected interventional effect given the observed history up to `t_intervene`, rather than
  full Pearlian abduction of post-`t_intervene` latent thresholds and dwells)
"""
struct RetrospectiveResult
    t_intervene::Float64
    u_at_intervention::Vector{Int}
    conditioned_ages::Union{Nothing, InitialHistory}
    residuals::Union{Nothing, SellkeResidualResult}
    observed_summary::Float64
    counterfactual::CounterfactualResult
end

function Base.show(io::IO, r::RetrospectiveResult)
    println(io, "RetrospectiveResult (t_intervene=$(r.t_intervene), observed=$(round(r.observed_summary; digits=4)))")
    print(io, r.counterfactual)
end

function _reconstruct_ages_at(prob::SellkeProblem, sol::SellkeSolution, t_int::Float64;
                              allow_approximate_ages::Bool = false,
                              auto_specs_override::Union{Nothing, Dict{Int, CompiledAutonomousExit}} = nothing)
    sol.events === nothing && return nothing
    sc = prob.report.structural
    ad = sc.adapted
    u_int = sol(t_int)
    t0 = prob.tspan[1]
    auto_specs = auto_specs_override !== nothing ? auto_specs_override : compile_autonomous_exits(prob.report)
    inf_kernels = _get_cached_infectivity_kernels(prob.report)
    has_nonexp_eff = _get_cached_has_nonexp(prob.report) ||
                     any(sp -> sp.policy !== :markov && sp.policy !== :absorbing, values(auto_specs))
    needs_exact_ages = has_nonexp_eff || _has_infectivity_kernels(ad)
    plan = _get_cached_driven_plan(prob.report, prob.exit_grouping)

    # Preserve non-fresh initial ages from prob.initial_condition if InitialHistory was provided
    init_ages_map = Dict{Int, Vector{Float64}}()
    if prob.initial_condition isa InitialHistory
        for (sp_sym, age_vec) in prob.initial_condition.ages
            idx = findfirst(==(sp_sym), ad.species_names)
            if idx !== nothing
                init_ages_map[idx] = Float64.(age_vec)
            end
        end
    end

    queues = Dict{Int, Vector{Float64}}()
    active_by_id = Dict{Int, Dict{UInt64, Float64}}()
    struct_driven_set = Set(sc.driven)
    auto_exits_rec = _get_cached_auto_exits_vec(prob.report)
    _, inf_dists_rec = _get_cached_het_dists(prob.report)
    kernels_rec = _get_cached_infectivity_kernels(prob.report)
    founder_seq = 0
    # Match exact global founder_seq ordering used by SellkeIndividual / SellkeHybrid / SellkeDiscrete
    for a in plan.active_auto
        queues[a] = Float64[]
        active_by_id[a] = Dict{UInt64, Float64}()
        spec_a = auto_exits_rec[a]
        has_inf_or_k = (inf_dists_rec[a] !== nothing) || (kernels_rec !== nothing && haskey(kernels_rec, a))
        if _should_skip_pruned_driven_founder(a, struct_driven_set, spec_a, has_inf_or_k)
            continue
        end
        ages_a = get(init_ages_map, a, nothing)
        for j in 1:prob.u0[a]
            founder_seq += 1
            t_ent = (ages_a !== nothing && j <= length(ages_a)) ? (t0 - ages_a[j]) : t0
            push!(queues[a], t_ent)
            active_by_id[a][pack_entity_id(0, founder_seq)] = t_ent
        end
    end
    for a in sc.autonomous
        haskey(queues, a) && continue
        queues[a] = fill(t0, prob.u0[a])
        active_by_id[a] = Dict{UInt64, Float64}()
    end

    ev = sol.events
    has_eids = length(ev.entity_ids) == length(ev.times)
    if needs_exact_ages && !has_eids && !allow_approximate_ages
        throw(ArgumentError("`retrospective_counterfactual` on non-Markovian or `@infectivity` models requires entity-level event histories (`SellkeIndividual` / `SellkeHybrid` with `save_events = true`), or pass `allow_approximate_ages = true` for FIFO approximation."))
    end

    for k in eachindex(ev.times)
        tk = ev.times[k]
        tk > t_int && break
        rx_idx = ev.reaction_ids[k]
        (1 <= rx_idx <= length(ad.reactions)) || continue
        rx = ad.reactions[rx_idx]
        eid = has_eids ? ev.entity_ids[k] : UInt64(0)
        for (sp, c) in rx.net
            if haskey(queues, sp)
                q = queues[sp]
                d = active_by_id[sp]
                if c > 0
                    for _ in 1:c
                        push!(q, tk)
                        if has_eids && eid != UInt64(0)
                            d[eid] = tk
                        end
                    end
                elseif c < 0
                    for _ in 1:(-c)
                        isempty(q) || popfirst!(q)
                        if has_eids && eid != UInt64(0) && haskey(d, eid)
                            delete!(d, eid)
                        end
                    end
                end
            end
        end
    end
    ages_dict = Dict{Symbol, Vector{Float64}}()
    for a in sc.autonomous
        cnt = u_int[a]
        cnt == 0 && continue
        # Active non-absorbing autonomous stages or compartments carrying @infectivity kernels need age conditioning
        has_ik_a = inf_kernels !== nothing && haskey(inf_kernels, a)
        ((haskey(auto_specs, a) && _is_active_auto_spec(auto_specs[a])) || has_ik_a) || continue
        d = active_by_id[a]
        q = queues[a]
        ages = Float64[]
        if has_eids && length(d) == cnt
            for t_ent in values(d)
                push!(ages, max(0.0, t_int - t_ent))
            end
            sort!(ages)
        elseif allow_approximate_ages || !needs_exact_ages
            for i in 1:min(cnt, length(q))
                push!(ages, max(0.0, t_int - q[end - i + 1]))
            end
            while length(ages) < cnt
                push!(ages, 0.0)
            end
        else
            throw(ArgumentError("`retrospective_counterfactual` could not reconstruct exact active entity ages for `:$(ad.species_names[a])` (tracked $(length(d)) IDs vs count $cnt); ensure `observed_sol` was simulated with `SellkeIndividual`/`SellkeHybrid` and `save_events = true`, or pass `allow_approximate_ages = true`."))
        end
        ages_dict[ad.species_names[a]] = ages
    end
    return isempty(ages_dict) ? nothing : InitialHistory(ages_dict)
end

"""
    retrospective_counterfactual(prob::SellkeProblem, observed_sol::SellkeSolution,
                                 t_intervene::Real, alt_interventions, summary_fn;
                                 alg = SellkeAuto(), n_replicates = 200, seed = 1,
                                 allow_approximate_ages = false, kwargs...) -> RetrospectiveResult

Evaluate a **history-conditioned prospective contrast** anchored at `t_intervene` on an
observed outbreak trajectory `observed_sol`:
1. Audits realized thresholds via `sellke_residuals(observed_sol)` (when full events were saved).
2. Reconstructs exact state counts and active infective ages at `t_intervene` into an `InitialHistory`.
3. Runs Sellke-coupled forward continuations from `t_intervene` to `prob.tspan[2]` comparing
   `alt_interventions` against the conditioned baseline.
"""
function retrospective_counterfactual(prob::SellkeProblem,
                                      observed_sol::SellkeSolution,
                                      t_intervene::Real,
                                      alt_interventions,
                                      summary_fn;
                                      alg = SellkeAuto(),
                                      n_replicates::Integer = 200,
                                      seed::Integer = 1,
                                      allow_approximate_ages::Bool = false,
                                      kwargs...)::RetrospectiveResult
    t_int = Float64(t_intervene)
    t0, t1 = prob.tspan
    (t0 <= t_int < t1) ||
        throw(ArgumentError("t_intervene=$t_int must satisfy tspan[1] ($t0) <= t_intervene < tspan[2] ($t1)."))

    sus_dists, inf_dists = _get_cached_het_dists(prob.report)
    if any(!isnothing, sus_dists) || any(!isnothing, inf_dists)
        throw(ArgumentError("`retrospective_counterfactual` requires homogeneous susceptibility and infectivity (memoryless Exp(1) residual thresholds)."))
    end
    if !isempty(_compile_driven_thresholds(prob.report))
        throw(ArgumentError("`retrospective_counterfactual` requires standard Exp(1) driven Sellke thresholds (not custom `[threshold]` distributions)."))
    end
    if observed_sol.alg isa SellkeNetwork
        throw(ArgumentError("`retrospective_counterfactual` currently supports well-mixed continuous-time models only; structured network/household trajectories cannot be reconstructed from aggregate counts."))
    end
    if observed_sol.alg isa SellkeDiscrete
        throw(ArgumentError("`retrospective_counterfactual` requires a continuous-time well-mixed `observed_sol`; discrete-time `SellkeDiscrete` trajectories are not supported."))
    end
    if _has_problem_flow(prob)
        throw(ArgumentError("`retrospective_counterfactual` does not currently support `@flow` / `ContinuousFlow` problems because continuous state `xc(t_intervene)` is not transferred into the post-intervention `remake`."))
    end
    if observed_sol.retcode !== SciMLBase.ReturnCode.Success
        throw(ArgumentError("`retrospective_counterfactual` requires a completed `observed_sol` with `retcode == ReturnCode.Success`; got `$(observed_sol.retcode)`."))
    end
    if observed_sol.alg isa SellkeHybrid && observed_sol.alg.continuous_flow !== nothing
        throw(ArgumentError("`retrospective_counterfactual` does not currently support `@flow` / `ContinuousFlow` trajectories because continuous state `xc(t_intervene)` is not transferred into the post-intervention `remake`."))
    end
    if !(prob.initial_condition === :fresh || prob.initial_condition isa InitialHistory) && !allow_approximate_ages
        throw(ArgumentError("`retrospective_counterfactual` requires `initial_condition = :fresh` or `InitialHistory` (random initial-age specifications such as `$(typeof(prob.initial_condition))` cannot be deterministically reconstructed from event ledgers). Pass `allow_approximate_ages = true` to override."))
    end
    if observed_sol.observation_mode !== :full_events && !allow_approximate_ages
        throw(ArgumentError("`retrospective_counterfactual` requires an `observed_sol` saved at full event resolution (`saveat = nothing`), or pass `allow_approximate_ages = true` to accept piecewise-constant state interpolation."))
    end

    # Track chronological pre-t_int parameter epochs so we validate active ages against `auto_final`
    # and reject per-species mixed-epoch dwell laws or absorbing->non-Markovian reactivations.
    base_ivs_compiled = _solution_interventions(observed_sol)
    ad_chk = prob.report.structural.adapted
    sc_chk = prob.report.structural
    auto_prev = compile_autonomous_exits(prob.report)
    p_running = copy(prob.report.param_values)
    sp_is_mixed = Dict{Int, Bool}()
    sp_was_reactivated = Dict{Int, Bool}()
    for iv in base_ivs_compiled
        iv.time > t_int && break
        isempty(iv.updates) && continue
        for (k, v) in iv.updates
            pi = findfirst(==(k), ad_chk.parameter_names)
            pi !== nothing && (p_running[ad_chk.parameters[pi]] = v)
        end
        rep_ep = classify_params(sc_chk, p_running; equivalence = prob.equivalence)
        auto_cur = compile_autonomous_exits(rep_ep)
        for sp_i in sc_chk.autonomous
            s_prev = get(auto_prev, sp_i, nothing)
            s_cur = get(auto_cur, sp_i, nothing)
            (s_prev === nothing || s_cur === nothing) && continue
            if !(s_prev.policy === :absorbing && s_cur.policy === :absorbing) &&
               !_auto_specs_equal(s_prev, s_cur)
                if !iv.carry_autonomous
                    sp_is_mixed[sp_i] = true
                elseif s_prev.policy === :absorbing && s_cur.policy !== :absorbing && s_cur.policy !== :markov
                    sp_was_reactivated[sp_i] = true
                end
            end
        end
        auto_prev = auto_cur
    end
    auto_final = auto_prev

    needs_exact_ages_prob = _get_cached_has_nonexp(prob.report) ||
                            any(sp -> sp.policy !== :markov && sp.policy !== :absorbing, values(auto_final)) ||
                            _has_infectivity_kernels(prob.report.structural.adapted)
    if needs_exact_ages_prob && observed_sol.events === nothing && !allow_approximate_ages
        throw(ArgumentError("`retrospective_counterfactual` on non-Markovian or `@infectivity` models requires `observed_sol` simulated with `save_events = true` (or pass `allow_approximate_ages = true` to restart ages as `:fresh`)."))
    end

    u_int = observed_sol(t_int)
    if !allow_approximate_ages
        for sp_i in sc_chk.autonomous
            u_int[sp_i] > 0 || continue
            sp_nm = ad_chk.species_names[sp_i]
            if get(sp_is_mixed, sp_i, false)
                throw(ArgumentError("`retrospective_counterfactual` cannot reconstruct mixed-epoch dwell laws for active occupants in `:$sp_nm` after a pre-`t_intervene` `carry_autonomous = false` parameter shift; use `carry_autonomous = true` or pass `allow_approximate_ages = true`."))
            elseif get(sp_was_reactivated, sp_i, false)
                throw(ArgumentError("`retrospective_counterfactual` cannot reconstruct exact conditional ages for active occupants in `:$sp_nm` that were reactivated from an absorbing epoch into a non-Markovian dwell law before `t_intervene`; pass `allow_approximate_ages = true` to override."))
            end
        end
    end

    ic_hist = _reconstruct_ages_at(prob, observed_sol, t_int;
                                   allow_approximate_ages = allow_approximate_ages,
                                   auto_specs_override = auto_final)
    res_audit = if observed_sol.observation_mode === :full_events && observed_sol.events !== nothing
        try
            sellke_residuals(observed_sol)
        catch err
            @warn "retrospective_counterfactual: sellke_residuals audit skipped" exception = err
            nothing
        end
    else
        nothing
    end

    obs_val = Float64(summary_fn(observed_sol))
    ic_eff = ic_hist === nothing ? :fresh : ic_hist

    # Strip already-applied state pulses at t <= t_int from baseline continuation (since u_int = observed_sol(t_int)
    # is right-continuous and already includes any pulse at t_int), while retaining active parameter shifts at t <= t_int
    # from BOTH problem-level and algorithm-level interventions on `observed_sol`.
    base_post_ivs = ScheduledIntervention[]
    pre_param_updates = Dict{Symbol, Float64}()
    t_pre_init = prevfloat(t_int)
    for iv in base_ivs_compiled
        if iv.time > t_int
            push!(base_post_ivs, iv)
        elseif !isempty(iv.updates)
            # Timestamp strictly < t_int so SellkeHybrid pre-applies active pre-t_int parameters BEFORE founder sampling!
            push!(base_post_ivs, ScheduledIntervention(min(iv.time, t_pre_init), iv.updates;
                                                       state_pulses = StatePulse[],
                                                       carry_autonomous = false))
            for (k, v) in iv.updates
                pre_param_updates[k] = v
            end
        end
    end
    prob_post_base = SciMLBase.remake(prob; u0 = u_int, tspan = (t_int, t1),
                                      initial_condition = ic_eff,
                                      interventions = isempty(base_post_ivs) ? nothing : base_post_ivs)
    # Propagate active pre-t_int parameter shifts from `observed_sol` onto `prob_post_alt` at `prevfloat(t_int)`
    # (strictly before `t_int`) unless overridden strictly before `t_int`, so founders at `t_int` inherit the exact
    # pre-`t_int` parameter regime while `alt_interventions` at `t == t_int` execute AFTER founders!
    alt_post_ivs = if isempty(pre_param_updates)
        alt_interventions
    else
        alt_compiled = if alt_interventions === nothing
            ScheduledIntervention[]
        else
            prob_alt_tmp = SciMLBase.remake(prob; u0 = u_int, tspan = (t_int, t1),
                                            initial_condition = ic_eff,
                                            interventions = alt_interventions)
            _resolve_problem_interventions(prob_alt_tmp, ScheduledIntervention[])
        end
        alt_strict_pre_keys = Set{Symbol}()
        for iv in alt_compiled
            if iv.time < t_int
                for (k, _) in iv.updates
                    push!(alt_strict_pre_keys, k)
                end
            end
        end
        inherited = Pair{Symbol, Float64}[k => v for (k, v) in pre_param_updates if !(k in alt_strict_pre_keys)]
        if isempty(inherited)
            isempty(alt_compiled) ? nothing : alt_compiled
        else
            combined = vcat([ScheduledIntervention(t_pre_init, inherited;
                                                   state_pulses = StatePulse[],
                                                   carry_autonomous = false)],
                            alt_compiled)
            sort!(combined; by = iv -> iv.time)
            combined
        end
    end
    prob_post_alt = SciMLBase.remake(prob; u0 = u_int, tspan = (t_int, t1),
                                     initial_condition = ic_eff,
                                     interventions = alt_post_ivs)

    cf = compare_interventions(prob_post_base, prob_post_alt, summary_fn;
                               alg = alg, n_replicates = n_replicates,
                               seed = seed, kwargs...)
    return RetrospectiveResult(t_int, u_int, ic_hist, res_audit, obs_val, cf)
end

# ---------------------------------------------------------------------------
# 4. Anderson (2012) Split-Coupled CTMC Simulation & Multi-Coupling Benchmark
# ---------------------------------------------------------------------------

"""
    SplitCoupledResult

Result of a single Anderson (2012) split-coupled CTMC trajectory pair `(prob0, prob1)`
sharing common propensities `min(a_j(x), b_j(y))` and separate residual propensities
`(a_j - b_j)_+`, `(b_j - a_j)_+`:
- `u_base::Vector{Int}`, `u_alt::Vector{Int}`: terminal state vectors at `tspan[2]`
- `t::Vector{Float64}`: joint jump times (only populated when `save_path = true`)
- `u_base_path`, `u_alt_path`: joint trajectory histories (when `save_path = true`)
- `n_shared_events`, `n_base_only_events`, `n_alt_only_events`: exact event split counts
- `first_divergence_time::Float64`: first time `u_base != u_alt` (`Inf` if paths never diverge)
"""
struct SplitCoupledResult
    u_base::Vector{Int}
    u_alt::Vector{Int}
    t::Vector{Float64}
    u_base_path::Vector{Vector{Int}}
    u_alt_path::Vector{Vector{Int}}
    n_shared_events::Int
    n_base_only_events::Int
    n_alt_only_events::Int
    first_divergence_time::Float64
end

"""
    simulate_split_coupled(prob_base::SellkeProblem, prob_alt::SellkeProblem;
                           seed::Integer = 1, replicate::Integer = 1,
                           save_path::Bool = false) -> SplitCoupledResult

Simulate an exact **Anderson (2012) split-coupled pair** of two autonomous Markovian
`SellkeProblem`s sharing the same reaction network structure (possibly differing in
parameters `p` or initial states `u0`), driving shared reaction events at rate
`min(a_j(x), b_j(y))` and unmatched residual events at rates `(a_j - b_j)_+` and
`(b_j - a_j)_+`.
"""
function simulate_split_coupled(prob_base::SellkeProblem, prob_alt::SellkeProblem;
                                seed::Integer = 1,
                                replicate::Integer = 1,
                                save_path::Bool = false)::SplitCoupledResult
    ad0 = prob_base.report.structural.adapted
    ad1 = prob_alt.report.structural.adapted
    (ad0.is_autonomous && ad1.is_autonomous &&
     _is_pure_markov(prob_base) && _is_pure_markov(prob_alt)) ||
        throw(ArgumentError("`simulate_split_coupled` requires autonomous homogeneous Markovian CTMC problems without flows, interventions, or heterogeneity."))
    prob_base.tspan == prob_alt.tspan ||
        throw(ArgumentError("`simulate_split_coupled` requires identical `tspan` on both problems; got $(prob_base.tspan) vs $(prob_alt.tspan)."))
    (ad0.species_names == ad1.species_names && length(ad0.reactions) == length(ad1.reactions)) ||
        throw(ArgumentError("`simulate_split_coupled` requires matching species and reaction counts."))

    net_stoich0 = _dense_net_stoich(ad0)
    net_stoich1 = _dense_net_stoich(ad1)
    net_stoich0 == net_stoich1 ||
        throw(ArgumentError("`simulate_split_coupled` requires matching net reaction stoichiometries between `prob_base` and `prob_alt`."))
    net_stoich = net_stoich0

    rgf0!, has_params0 = _get_param_propensity_rgf(ad0)
    rgf1!, has_params1 = _get_param_propensity_rgf(ad1)
    n_sp = length(ad0.species_names)
    n_rx = length(net_stoich)
    ua = Int.(copy(prob_base.u0))
    ub = Int.(copy(prob_alt.u0))
    pa = _prob_pvec(prob_base)
    pb = _prob_pvec(prob_alt)
    t = Float64(prob_base.tspan[1])
    t_end = Float64(prob_base.tspan[2])

    rng = Random.Xoshiro((seed % UInt64) * 0x9e3779b97f4a7c15 + (replicate % UInt64))
    fa = zeros(Float64, n_sp)
    fb = zeros(Float64, n_sp)
    ra = zeros(Float64, n_rx)
    rb = zeros(Float64, n_rx)

    ts = save_path ? Float64[t] : Float64[]
    pa_path = save_path ? Vector{Vector{Int}}([copy(ua)]) : Vector{Vector{Int}}()
    pb_path = save_path ? Vector{Vector{Int}}([copy(ub)]) : Vector{Vector{Int}}()

    n_shared = 0
    n_base_only = 0
    n_alt_only = 0
    first_div = ua == ub ? Inf : t

    while t < t_end
        @inbounds for k in 1:n_sp
            fa[k] = Float64(ua[k])
            fb[k] = Float64(ub[k])
        end
        _eval_prop_pvec!(rgf0!, has_params0, ra, fa, pa, t)
        _eval_prop_pvec!(rgf1!, has_params1, rb, fb, pb, t)

        tot = 0.0
        r_max = 0.0
        @inbounds for r in 1:n_rx
            a_en = _is_rx_enabled(ad0.reactions[r], ua)
            b_en = _is_rx_enabled(ad1.reactions[r], ub)
            a_raw = a_en ? ra[r] : 0.0
            b_raw = b_en ? rb[r] : 0.0
            (isfinite(a_raw) && a_raw >= -1e-12) ||
                throw(DomainError(a_raw, "simulate_split_coupled: invalid propensity for base reaction $r at t=$t."))
            (isfinite(b_raw) && b_raw >= -1e-12) ||
                throw(DomainError(b_raw, "simulate_split_coupled: invalid propensity for alt reaction $r at t=$t."))
            a = a_raw > 0.0 ? a_raw : 0.0
            b = b_raw > 0.0 ? b_raw : 0.0
            ra[r] = a
            rb[r] = b
            mab = max(a, b)
            mab > r_max && (r_max = mab)
            tot += mab
        end
        r_max <= 0.0 && break

        scale_split = isfinite(tot) ? 1.0 : (1.0 / r_max)
        tot_s = tot
        if scale_split != 1.0
            tot_s = 0.0
            @inbounds for r in 1:n_rx
                tot_s += max(ra[r], rb[r]) * scale_split
            end
        end

        e_wait = -log(rand(rng))
        dt = scale_split == 1.0 ? (e_wait / tot_s) : ((e_wait / tot_s) / r_max)
        t += dt
        t > t_end && break

        u_draw = rand(rng) * tot_s
        acc = 0.0
        @inbounds for r in 1:n_rx
            a = ra[r] * scale_split; b = rb[r] * scale_split
            c_shared = min(a, b)
            acc += c_shared
            if u_draw <= acc
                ns = net_stoich[r]
                for k in 1:n_sp
                    ua[k] += ns[k]
                    ub[k] += ns[k]
                end
                n_shared += 1
                break
            end
            if a > b
                acc += (a - b)
                if u_draw <= acc
                    ns = net_stoich[r]
                    for k in 1:n_sp
                        ua[k] += ns[k]
                    end
                    n_base_only += 1
                    break
                end
            elseif b > a
                acc += (b - a)
                if u_draw <= acc
                    ns = net_stoich[r]
                    for k in 1:n_sp
                        ub[k] += ns[k]
                    end
                    n_alt_only += 1
                    break
                end
            end
        end

        if isinf(first_div) && ua != ub
            first_div = t
        end
        if save_path
            push!(ts, t)
            push!(pa_path, copy(ua))
            push!(pb_path, copy(ub))
        end
    end

    if save_path && isfinite(t_end) && (isempty(ts) || ts[end] < t_end)
        push!(ts, t_end)
        push!(pa_path, copy(ua))
        push!(pb_path, copy(ub))
    end

    return SplitCoupledResult(ua, ub, ts, pa_path, pb_path,
                              n_shared, n_base_only, n_alt_only, first_div)
end

"""
    CouplingComparisonRow

Benchmark summary for one coupling scheme in [`compare_couplings`](@ref):
- `coupling::Symbol`: `:independent`, `:order_stat`, `:individual`, or `:split`
- `diff_mean`, `diff_se`, `ci95`: paired contrast `E[f(alt) - f(base)]` and uncertainty
- `corr`: empirical correlation `Corr(f(base), f(alt))`
- `vrf`: Variance Reduction Factor `(Var(base) + Var(alt)) / Var(alt - base)` (`< 1` indicates
  common randomness *hurt* variance!)
- `wall_seconds`: elapsed wall time
"""
struct CouplingComparisonRow
    coupling::Symbol
    diff_mean::Float64
    diff_se::Float64
    ci95::Tuple{Float64, Float64}
    corr::Float64
    vrf::Float64
    wall_seconds::Float64
end

"""
    compare_couplings(prob_base::SellkeProblem, prob_alt::SellkeProblem,
                      f_state; couplings = [:independent, :order_stat, :individual, :split],
                      n_replicates::Integer = 400, seed::Integer = 1) -> Vector{CouplingComparisonRow}

Empirically compare variance reduction across coupling schemes on a paired
intervention contrast `Δ = f_state(u_alt(T)) - f_state(u_base(T))`:
- `:independent`: independent random streams (reference `VRF ≈ 1.0`)
- `:order_stat`: pathwise monotone (comonotonic order-statistic) Sellke coupling (`SellkeOrderStat`)
- `:individual`: entity-keyed individual Sellke coupling (`SellkeIndividual` / `SellkeHybrid`)
- `:split`: Anderson (2012) split-coupled Poisson clocks (`simulate_split_coupled`, Markovian only)
"""
function compare_couplings(prob_base::SellkeProblem, prob_alt::SellkeProblem,
                           f_state;
                           couplings::AbstractVector{Symbol} = [:independent, :order_stat, :individual, :split],
                           n_replicates::Integer = 400,
                           seed::Integer = 1)::Vector{CouplingComparisonRow}
    M = Int(n_replicates)
    M >= 2 || throw(ArgumentError("compare_couplings requires n_replicates >= 2; got $n_replicates."))
    rows = CouplingComparisonRow[]

    if _has_susceptibility_kernels(prob_base.report.structural.adapted) ||
       _has_susceptibility_kernels(prob_alt.report.structural.adapted)
        throw(ArgumentError("`compare_couplings` does not support continuous `@susceptibility` waning models; use `compare_interventions(..., alg = SellkeWaning())` for coupled waning counterfactuals."))
    end

    has_iv_or_flow = _has_problem_interventions(prob_base) || _has_problem_interventions(prob_alt) ||
                     _has_problem_flow(prob_base) || _has_problem_flow(prob_alt) ||
                     _has_infectivity_kernels(prob_base.report.structural.adapted) ||
                     _has_infectivity_kernels(prob_alt.report.structural.adapted) ||
                     !prob_base.report.structural.adapted.is_autonomous ||
                     !prob_alt.report.structural.adapted.is_autonomous
    sus_b, inf_b = _get_cached_het_dists(prob_base.report)
    sus_a, inf_a = _get_cached_het_dists(prob_alt.report)
    needs_individual = any(!isnothing, sus_b) || any(!isnothing, inf_b) ||
                       any(!isnothing, sus_a) || any(!isnothing, inf_a) ||
                       !isempty(_compile_driven_thresholds(prob_base.report)) ||
                       !isempty(_compile_driven_thresholds(prob_alt.report)) ||
                       prob_base.equivalence !== :counts || prob_alt.equivalence !== :counts

    saveat_b = isfinite(prob_base.tspan[2]) ? Float64[prob_base.tspan[2]] : nothing
    saveat_a = isfinite(prob_alt.tspan[2]) ? Float64[prob_alt.tspan[2]] : nothing
    is_rtc = (prob_base.report.level === :rtc || prob_alt.report.level === :rtc)
    for cpl in couplings
        t0 = time()
        yb = Vector{Float64}(undef, M)
        ya = Vector{Float64}(undef, M)

        if cpl === :split
            for r in 1:M
                sr = simulate_split_coupled(prob_base, prob_alt; seed = seed, replicate = r)
                yb[r] = Float64(f_state(sr.u_base))
                ya[r] = Float64(f_state(sr.u_alt))
            end
        elseif cpl === :order_stat
            is_rtc && throw(ArgumentError("compare_couplings(:order_stat) requires :final_size or :trajectory models; got :rtc (use :independent or :split)."))
            alg = has_iv_or_flow ? SellkeHybrid() : (needs_individual ? SellkeIndividual() : SellkeOrderStat())
            for r in 1:M
                n_r = SellkeNoise(seed, r)
                sb = solve(remake(prob_base; noise = n_r), alg; saveat = saveat_b)
                sa = solve(remake(prob_alt;  noise = n_r), alg; saveat = saveat_a)
                if sb.retcode !== SciMLBase.ReturnCode.Success || sa.retcode !== SciMLBase.ReturnCode.Success
                    throw(ErrorException("compare_couplings(:order_stat): simulation terminated early (base=$(sb.retcode), alt=$(sa.retcode)); increase `maxevents`."))
                end
                yb[r] = Float64(f_state(sb.u[end]))
                ya[r] = Float64(f_state(sa.u[end]))
            end
        elseif cpl === :individual
            is_rtc && throw(ArgumentError("compare_couplings(:individual) requires :final_size or :trajectory models; got :rtc (use :independent or :split)."))
            alg = has_iv_or_flow ? SellkeHybrid(; force_per_agent = true) :
                                   SellkeIndividual(; force_per_agent = true)
            for r in 1:M
                n_r = SellkeNoise(seed, r)
                sb = solve(remake(prob_base; noise = n_r), alg; saveat = saveat_b)
                sa = solve(remake(prob_alt;  noise = n_r), alg; saveat = saveat_a)
                if sb.retcode !== SciMLBase.ReturnCode.Success || sa.retcode !== SciMLBase.ReturnCode.Success
                    throw(ErrorException("compare_couplings(:individual): simulation terminated early (base=$(sb.retcode), alt=$(sa.retcode)); increase `maxevents`."))
                end
                yb[r] = Float64(f_state(sb.u[end]))
                ya[r] = Float64(f_state(sa.u[end]))
            end
        elseif cpl === :independent
            alg = is_rtc ? SellkeRTC() : (has_iv_or_flow ? SellkeHybrid() : (needs_individual ? SellkeIndividual() : SellkeOrderStat()))
            seed_alt = (seed % UInt64) ⊻ 0x517cc1b727220a95
            for r in 1:M
                sb = solve(remake(prob_base; noise = SellkeNoise(seed, r)), alg; saveat = saveat_b)
                sa = solve(remake(prob_alt;  noise = SellkeNoise(seed_alt, r)), alg; saveat = saveat_a)
                if sb.retcode !== SciMLBase.ReturnCode.Success || sa.retcode !== SciMLBase.ReturnCode.Success
                    throw(ErrorException("compare_couplings(:independent): simulation terminated early (base=$(sb.retcode), alt=$(sa.retcode)); increase `maxevents`."))
                end
                yb[r] = Float64(f_state(sb.u[end]))
                ya[r] = Float64(f_state(sa.u[end]))
            end
        else
            throw(ArgumentError("Unknown coupling :$cpl; expected :independent, :order_stat, :individual, or :split."))
        end

        cf_row = _summarize_counterfactual(yb, ya)
        md = cf_row.mean_diff
        dse = cf_row.se_diff
        push!(rows, CouplingComparisonRow(cpl, md, dse,
                                          (md - 1.959963984540054 * dse, md + 1.959963984540054 * dse),
                                          cf_row.corr, cf_row.vrf, time() - t0))
    end
    return rows
end
