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
    m = 0.0
    @inbounds for i in 1:n
        m += y_share[i] + y_ab[i]
    end
    m /= (2.0 * n)
    num = 0.0
    den = 0.0
    @inbounds for i in 1:n
        a = y_share[i] - m
        b = y_ab[i] - m
        num += a * b
        den += 0.5 * (a * a + b * b)
    end
    return den > 0.0 ? num / den : 0.0
end

@inline function _jansen_st(y_ref::AbstractVector{Float64}, y_ab::AbstractVector{Float64},
                            total_var::Float64)::Float64
    total_var > 0.0 || return 0.0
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
    if any(sp -> length(sp.dists) > 1 || sp.policy === :branching || !isempty(sp.branch_probs), values(auto_specs))
        push!(lanes, :branch)
    end
    if any(s -> (sp = _species_spec(ad, s); sp !== nothing && sp.susceptibility !== nothing), sc.driven)
        push!(lanes, :het_sus)
    end
    if any(s -> (sp = _species_spec(ad, s); sp !== nothing && sp.infectivity !== nothing), sc.autonomous)
        push!(lanes, :het_inf)
    end
    return lanes
end

function _select_coupled_alg(prob::SellkeProblem, alg)
    !(alg isa SellkeAuto) && return alg
    # For well-mixed :counts problems without flows/interventions/kernels/het_sus/thresh,
    # SellkeOrderStat gives exact Fréchet–Hoeffding monotone coupling!
    if !_has_problem_flow(prob) && !_has_problem_interventions(prob) &&
       !_has_infectivity_kernels(prob.report.structural.adapted) &&
       prob.report.structural.adapted.is_autonomous &&
       prob.equivalence === :counts &&
       (prob.report.level === :final_size || prob.report.level === :trajectory)
        sc = prob.report.structural
        ad = sc.adapted
        has_het_sus = any(s -> (sp = _species_spec(ad, s); sp !== nothing && sp.susceptibility !== nothing), sc.driven)
        has_thresh = any(s -> (sp = _species_spec(ad, s); sp !== nothing && sp.threshold !== nothing), sc.driven)
        if !has_het_sus && !has_thresh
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
    for l in lane_list
        haskey(SELLKE_LANE_GROUPS, l) ||
            throw(ArgumentError("Unknown lane group `:$l` in sellke_sobol."))
    end

    n_p = length(param_priors)
    p_names = Symbol[first(pr) for pr in param_priors]
    p_dists = UnivariateDistribution[last(pr) for pr in param_priors]
    n_l = length(lane_list)
    n_factors = n_p + n_l
    n_factors >= 1 || throw(ArgumentError("sellke_sobol requires at least one parameter prior or stochastic lane."))

    resolved_alg = _select_coupled_alg(prob, alg)

    # Generate independent parameter matrices A, B (Nb × n_p) via deterministic Philox
    seed_a = UInt64(seed)
    seed_b = (UInt64(seed) * 0x9e3779b97f4a7c15) ⊻ 0xbf58476d1ce4e5b9
    seed_b == seed_a && (seed_b += UInt64(1))
    seed_pA = seed_a ⊻ 0x94d049bb133111eb
    seed_pB = seed_b ⊻ 0x2545f4914f6cdd1d

    θA = Matrix{Float64}(undef, Nb, n_p)
    θB = Matrix{Float64}(undef, Nb, n_p)
    for i in 1:Nb
        nA = SellkeNoise(seed_pA, i)
        nB = SellkeNoise(seed_pB, i)
        for j in 1:n_p
            θA[i, j] = Float64(Distributions.quantile(p_dists[j], draw_uniform(nA, UInt64(1), j, 0, 1)))
            θB[i, j] = Float64(Distributions.quantile(p_dists[j], draw_uniform(nB, UInt64(1), j, 0, 1)))
        end
    end

    @inline function eval_run(p_row::Vector{Pair{Symbol, Float64}}, noise_tape::AbstractSellkeNoise)::Float64
        pr = isempty(p_row) ? prob : SciMLBase.remake(prob; p = p_row)
        sol = SciMLBase.solve(pr, resolved_alg; noise = noise_tape, kwargs...)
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

    # Pooled sample mean & variance across yA and yB
    y_all = vcat(yA, yB)
    t_mean = sum(y_all) / length(y_all)
    t_var = sum((v - t_mean)^2 for v in y_all) / (length(y_all) - 1)

    factors = vcat(p_names, lane_list)
    kinds = vcat(fill(:epistemic, n_p), fill(:aleatoric, n_l))
    S1 = Vector{Float64}(undef, n_factors)
    ST = Vector{Float64}(undef, n_factors)
    for k in 1:n_factors
        S1[k] = _janon_s1(yB, yAB[k])
        ST[k] = _jansen_st(yA, yAB[k], t_var)
    end

    epistemic_share = n_p > 0 ? _janon_s1(yB, y_swap) : 0.0
    aleatoric_share = n_p > 0 ? _jansen_st(yB, y_swap, t_var) : 1.0

    # Bootstrap 95% confidence intervals
    S1_ci = [(S1[k], S1[k]) for k in 1:n_factors]
    ST_ci = [(ST[k], ST[k]) for k in 1:n_factors]
    epi_ci = (epistemic_share, epistemic_share)
    ale_ci = (aleatoric_share, aleatoric_share)

    if n_boot >= 20 && t_var > 0.0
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
                ya_b[i] = yA[idx_b[i]]
                yb_b[i] = yB[idx_b[i]]
                ys_b[i] = y_swap[idx_b[i]]
            end
            mb = (sum(ya_b) + sum(yb_b)) / (2.0 * Nb)
            vb = (sum((v - mb)^2 for v in ya_b) + sum((v - mb)^2 for v in yb_b)) / (2.0 * Nb - 1.0)
            for k in 1:n_factors
                for i in 1:Nb
                    yab_b[i] = yAB[k][idx_b[i]]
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
    mb = sum(base_vals) / M
    ma = sum(alt_vals) / M
    md = ma - mb
    vb = M > 1 ? sum((x - mb)^2 for x in base_vals) / (M - 1) : 0.0
    va = M > 1 ? sum((x - ma)^2 for x in alt_vals) / (M - 1) : 0.0
    vd = M > 1 ? sum((x - md)^2 for x in diffs) / (M - 1) : 0.0
    se = sqrt(vd / M)
    cov_ab = M > 1 ? sum((base_vals[i] - mb) * (alt_vals[i] - ma) for i in 1:M) / (M - 1) : 0.0
    corr = (vb > 0.0 && va > 0.0) ? clamp(cov_ab / sqrt(vb * va), -1.0, 1.0) : 0.0
    vrf = vd > 0.0 ? (vb + va) / vd : ((vb + va) == 0.0 ? 1.0 : Inf)
    return CounterfactualResult(mb, ma, md, se, (md - 1.96 * se, md + 1.96 * se),
                                corr, vrf, base_vals, alt_vals, diffs, M)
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
Automatically uses `SellkeOrderStat` when both models qualify for monotone
Fréchet–Hoeffding coupling, or entity-keyed `SellkeIndividual`/`SellkeHybrid`/`SellkeNetwork`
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
    # numbering for maximal monotone coupling when one side requires SellkeHybrid (e.g. interventions).
    if alg isa SellkeAuto && typeof(alg_base) != typeof(alg_alt)
        if alg_alt isa SellkeHybrid && (alg_base isa SellkeOrderStat || alg_base isa SellkeIndividual)
            alg_base = alg_alt
        elseif alg_base isa SellkeHybrid && (alg_alt isa SellkeOrderStat || alg_alt isa SellkeIndividual)
            alg_alt = alg_base
        end
    end

    base_vals = Vector{Float64}(undef, M)
    alt_vals = Vector{Float64}(undef, M)
    for rep in 1:M
        noise = SellkeNoise(seed, rep)
        sb = SciMLBase.solve(prob_base, alg_base; noise = noise, kwargs...)
        sa = SciMLBase.solve(prob_alt, alg_alt; noise = noise, kwargs...)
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

Result of [`retrospective_counterfactual`](@ref):
- `t_intervene`: intervention onset time on the observed outbreak
- `u_at_intervention`: exact species count vector at `t_intervene`
- `conditioned_ages`: reconstructed `InitialHistory` ages for active autonomous individuals
- `residuals`: optional `SellkeResidualResult` auditing realized thresholds `Q̂_i = A_i(T_i)`
- `observed_summary`: summary value of the actual observed trajectory
- `counterfactual`: `CounterfactualResult` comparing post-`t_intervene` alternative policy
  against the conditioned post-`t_intervene` baseline policy under shared `SellkeNoise`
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

function _reconstruct_ages_at(prob::SellkeProblem, sol::SellkeSolution, t_int::Float64)
    sol.events === nothing && return nothing
    sc = prob.report.structural
    ad = sc.adapted
    u_int = sol(t_int)
    # Track active entry times in each autonomous compartment (FIFO approximation when
    # individual IDs aren't stored on EventLedger, matching exact active counts at t_int)
    t0 = prob.tspan[1]
    queues = Dict{Int, Vector{Float64}}()
    for a in sc.autonomous
        # Initial founders entered at t0 (with age 0 unless InitialHistory was provided)
        queues[a] = fill(t0, prob.u0[a])
    end
    ev = sol.events
    has_eids = length(ev.entity_ids) == length(ev.times)
    # Track exact active entity_id => enter_time when entity_ids are recorded, else FIFO
    active_by_id = Dict{Int, Dict{UInt64, Float64}}()
    for a in sc.autonomous
        active_by_id[a] = Dict{UInt64, Float64}()
        for j in 1:prob.u0[a]
            active_by_id[a][pack_entity_id(0, j)] = t0
        end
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
        d = active_by_id[a]
        q = queues[a]
        ages = Float64[]
        if has_eids && length(d) == cnt
            for t_ent in values(d)
                push!(ages, max(0.0, t_int - t_ent))
            end
            sort!(ages)
        else
            for i in 1:min(cnt, length(q))
                push!(ages, max(0.0, t_int - q[end - i + 1]))
            end
            while length(ages) < cnt
                push!(ages, 0.0)
            end
        end
        ages_dict[ad.species_names[a]] = ages
    end
    return isempty(ages_dict) ? nothing : InitialHistory(ages_dict)
end

"""
    retrospective_counterfactual(prob::SellkeProblem, observed_sol::SellkeSolution,
                                 t_intervene::Real, alt_interventions, summary_fn;
                                 alg = SellkeAuto(), n_replicates = 200, seed = 1,
                                 kwargs...) -> RetrospectiveResult

Condition on an actual observed outbreak trajectory `observed_sol` up to time `t_intervene`:
1. Audits realized Sellke thresholds `Q̂_i = A_i(T_i)` via `sellke_residuals` (when
   `observed_sol.events !== nothing`).
2. Extracts the exact population state `u(t_intervene)` and reconstructs active autonomous
   compartment ages into an [`InitialHistory`](@ref) so non-Markovian residual sojourns
   are properly conditioned on having survived to `t_intervene`.
3. Conditions surviving susceptibles on `Q_i > A_i(t_intervene)` (memoryless residual
   `Exp(1)` thresholds) and runs coupled prospective counterfactual trajectories on
   `(t_intervene, tspan[2])` comparing `alt_interventions` against the baseline policy.
"""
function retrospective_counterfactual(prob::SellkeProblem,
                                      observed_sol::SellkeSolution,
                                      t_intervene::Real,
                                      alt_interventions,
                                      summary_fn;
                                      alg = SellkeAuto(),
                                      n_replicates::Integer = 200,
                                      seed::Integer = 1,
                                      kwargs...)::RetrospectiveResult
    t_int = Float64(t_intervene)
    t0, t1 = prob.tspan
    (t0 <= t_int < t1) ||
        throw(ArgumentError("t_intervene=$t_int must satisfy tspan[1] ($t0) <= t_intervene < tspan[2] ($t1)."))

    u_int = observed_sol(t_int)
    ic_hist = _reconstruct_ages_at(prob, observed_sol, t_int)
    res_audit = if observed_sol.observation_mode === :full_events
        try
            sellke_residuals(observed_sol)
        catch
            nothing
        end
    else
        nothing
    end

    obs_val = Float64(summary_fn(observed_sol))
    ic_eff = ic_hist === nothing ? :fresh : ic_hist

    prob_post_base = SciMLBase.remake(prob; u0 = u_int, tspan = (t_int, t1),
                                      initial_condition = ic_eff)
    prob_post_alt = SciMLBase.remake(prob; u0 = u_int, tspan = (t_int, t1),
                                     initial_condition = ic_eff,
                                     interventions = alt_interventions)

    cf = compare_interventions(prob_post_base, prob_post_alt, summary_fn;
                               alg = alg, n_replicates = n_replicates,
                               seed = seed, kwargs...)
    return RetrospectiveResult(t_int, u_int, ic_hist, res_audit, obs_val, cf)
end
