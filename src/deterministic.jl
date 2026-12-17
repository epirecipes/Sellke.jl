# ===========================================================================
# Truly Deterministic & Quasi-Monte Carlo (QMC) Sellke Trajectories
# ===========================================================================
#
# Provides:
# 1. `DeterministicSellke` algorithm (harmonic expected order statistics,
#    midpoint quantiles, median spacings + van der Corput stratified / mean /
#    median sojourns) runnable through `solve(prob, DeterministicSellke(...))`.
# 2. `deterministic_sellke(prob; ...)` ergonomic wrapper.
# 3. `continuum_sellke(prob; ...)` measure-valued Kermack–McKendrick / Laplace
#    renewal trajectory compiled directly from a single-type `SellkeProblem`.
# 4. `qmc_ensemble(prob, alg, summary_fn, M; n_shifts, ...)` Cranley–Patterson
#    randomized Halton QMC ensemble estimator with exact shift-based SE & VRF.

"""
    DeterministicSellke(; threshold_mode = :harmonic, dwell_mode = :stratified,
                          engine = :auto)

Truly deterministic Sellke trajectory algorithm (zero Monte Carlo noise):
- `threshold_mode`:
  - `:harmonic` (default) — exact expected Rényi order statistics `Q_(k) = H_{S_0} - H_{S_0 - k}`.
  - `:midpoint` — exact midpoint quantiles `q_k = -log(1 - (k - 0.5) / S_0)`.
  - `:median` — exact median Rényi spacings (`E_k = log(2)`).
- `dwell_mode`:
  - `:stratified` (default) — van der Corput base-2 radical inverse `ϕ_2(idx)` preserving
    the full empirical dispersion of non-Dirac infectious periods across every active cohort.
  - `:mean` — replaces each sojourn draw with `mean(d)`.
  - `:median` — replaces each sojourn draw with `quantile(d, 0.5)`.
- `engine`: `:auto` (uses `SellkeOrderStat` for homogeneous well-mixed models, else the
  auto-selected Sellke engine), `:order_stat`, `:individual`, or `:hybrid`.
"""
struct DeterministicSellke <: AbstractSellkeAlgorithm
    threshold_mode::Symbol
    dwell_mode::Symbol
    engine::Symbol
    function DeterministicSellke(; threshold_mode::Symbol = :harmonic,
                                   dwell_mode::Symbol = :stratified,
                                   engine::Symbol = :auto)
        threshold_mode in (:harmonic, :midpoint, :median) ||
            throw(ArgumentError("threshold_mode must be :harmonic, :midpoint, or :median; got :$threshold_mode."))
        dwell_mode in (:stratified, :mean, :median) ||
            throw(ArgumentError("dwell_mode must be :stratified, :mean, or :median; got :$dwell_mode."))
        engine in (:auto, :order_stat, :individual, :hybrid) ||
            throw(ArgumentError("engine must be :auto, :order_stat, :individual, or :hybrid; got :$engine."))
        return new(threshold_mode, dwell_mode, engine)
    end
end

@inline function _species_spec(ad::AdaptedSystem, s::Int)
    meta = ad.system_metadata
    (meta === nothing || isempty(meta.species_specs)) && return nothing
    return get(meta.species_specs, ad.species_names[s], nothing)
end

function _infer_class_susceptibles(prob::SellkeProblem)::Vector{Int}
    sc = prob.report.structural
    return isempty(sc.driven) ? Int[] : Int[Int(prob.u0[s]) for s in sc.driven]
end

function _infer_qmc_layout(prob::SellkeProblem)::Tuple{Int, Int, Int}
    sc = prob.report.structural
    plan = _get_cached_driven_plan(prob.report, prob.exit_grouping)
    auto_specs = compile_autonomous_exits(prob.report)
    n_founders = isempty(sc.driven) ? max(1, sum(Int, prob.u0)) :
                 max(1, sum(Int(prob.u0[a]) for a in sc.autonomous; init = 0))
    has_sub0 = any(a -> haskey(auto_specs, a) && !isempty(auto_specs[a].dists) &&
                        auto_specs[a].policy in (:markov, :branching, :composite), sc.autonomous)
    has_comp = any(a -> haskey(auto_specs, a) && !isempty(auto_specs[a].dists) &&
                        auto_specs[a].policy === :competing, sc.autonomous)
    dwell_sub = if has_sub0 && !has_comp
        0
    elseif has_comp && !has_sub0
        1
    else
        -1
    end
    n_classes = max(1, length(plan.active_driven))
    return (n_founders, dwell_sub, n_classes)
end

function _resolve_deterministic_engine(prob::SellkeProblem, alg::DeterministicSellke;
                                       need_tree::Bool = false)
    if alg.engine === :order_stat
        return SellkeOrderStat()
    elseif alg.engine === :individual
        return SellkeIndividual()
    elseif alg.engine === :hybrid
        return SellkeHybrid(CalendarTimeInversion())
    end
    # :auto: handle @susceptibility waning first, then prefer SellkeOrderStat when eligible
    if _has_susceptibility_kernels(prob.report.structural.adapted)
        return SellkeWaning()
    end
    if _has_problem_flow(prob) || _has_problem_interventions(prob) ||
       _has_infectivity_kernels(prob.report.structural.adapted) ||
       !prob.report.structural.adapted.is_autonomous
        return SellkeHybrid(CalendarTimeInversion())
    end
    report = prob.report
    sc = report.structural
    ad = sc.adapted
    has_het_driven = any(s -> begin
        sp = _species_spec(ad, s)
        sp !== nothing && (sp.susceptibility !== nothing || sp.infectivity !== nothing)
    end, sc.driven)
    has_thresh = !isempty(_compile_driven_thresholds(prob.report))
    if !need_tree && (report.level === :final_size || report.level === :trajectory) &&
       !has_het_driven && !has_thresh && prob.equivalence === :counts
        return SellkeOrderStat()
    end
    return _select_auto_alg(prob)
end

function SciMLBase.solve(prob::SellkeProblem, alg::DeterministicSellke;
                         saveat = nothing,
                         save_events = nothing,
                         save_transmission_tree = nothing,
                         maxevents = nothing,
                         noise::Union{Nothing, AbstractSellkeNoise} = nothing,
                         seed::Union{Nothing, Integer} = nothing,
                         replicate::Union{Nothing, Integer} = nothing,
                         kwargs...)
    det_noise = noise isa DeterministicSellkeNoise ? noise :
                DeterministicSellkeNoise(alg.threshold_mode,
                                         alg.dwell_mode,
                                         isempty(prob.report.structural.driven) ? sum(Int, prob.u0) :
                                             sum(Int(prob.u0[s]) for s in prob.report.structural.driven),
                                         0,
                                         _infer_class_susceptibles(prob))
    need_tree = save_transmission_tree !== nothing ? Bool(save_transmission_tree) :
                Bool(get(prob.kwargs, :save_transmission_tree, false))
    inner_alg = _resolve_deterministic_engine(prob, alg; need_tree = need_tree)
    sol = if inner_alg isa SellkeWaning
        save_ev_eff = save_events !== nothing ? Bool(save_events) : Bool(get(prob.kwargs, :save_events, false))
        if save_ev_eff || need_tree
            throw(ArgumentError("`DeterministicSellke` on `@susceptibility` waning models (`SellkeWaning`) does not support `save_events = true` or `save_transmission_tree = true`."))
        end
        SciMLBase.solve(prob, inner_alg;
                        saveat = saveat,
                        save_events = save_ev_eff,
                        save_transmission_tree = need_tree,
                        maxevents = maxevents,
                        noise = det_noise,
                        kwargs...)
    else
        SciMLBase.solve(prob, inner_alg;
                        saveat = saveat,
                        save_events = save_events,
                        save_transmission_tree = save_transmission_tree,
                        maxevents = maxevents,
                        noise = det_noise,
                        kwargs...)
    end
    if !(sol isa SellkeSolution)
        return sol
    end
    return SellkeSolution(sol.t, sol.u, prob, alg, sol.retcode,
                          sol.species_names, sol.events, sol.n_events,
                          sol.rebase_count, sol.min_margin, sol.severity,
                          sol.final_pressure, det_noise, sol.report,
                          sol.transmission_tree, sol.hybrid_metadata, sol.observation_mode)
end

"""
    deterministic_sellke(prob::SellkeProblem; threshold_mode = :harmonic,
                         dwell_mode = :stratified, engine = :auto, kwargs...) -> SellkeSolution

Convenience wrapper for `solve(prob, DeterministicSellke(; threshold_mode, dwell_mode, engine); kwargs...)`.
"""
function deterministic_sellke(prob::SellkeProblem;
                              threshold_mode::Symbol = :harmonic,
                              dwell_mode::Symbol = :stratified,
                              engine::Symbol = :auto,
                              kwargs...)
    alg = DeterministicSellke(; threshold_mode = threshold_mode,
                              dwell_mode = dwell_mode, engine = engine)
    return SciMLBase.solve(prob, alg; kwargs...)
end

"""
    continuum_sellke(prob::SellkeProblem; susceptibility = HomogeneousSusceptibility(),
                     dt = 0.05)

Compile a single-susceptible, single-infectious SIR `SellkeProblem` (including arbitrary
non-exponential dwell distributions `~ Gamma`/`~ Weibull`/`~ LogNormal`/`~ Dirac` and
optional `@infectivity` kernels) into its exact **continuum measure-valued Sellke**
(Kermack–McKendrick renewal) trajectory via [`laplace_renewal_trajectory`](@ref).

Returns `(t, S, I, I_eff, R, H, h_eff, β_eff, dwell_dist)` scaled to population counts `N`.
"""
function continuum_sellke(prob::SellkeProblem;
                          susceptibility::AbstractSusceptibilityMap = HomogeneousSusceptibility(),
                          dt::Real = 0.05)
    sc = prob.report.structural
    ad = sc.adapted
    if _has_problem_flow(prob) || _has_problem_interventions(prob) ||
       !ad.is_autonomous || any(rx -> rx.time_dependent, ad.reactions)
        throw(ArgumentError("`continuum_sellke(prob)` requires an autonomous closed SIR/renewal model without continuous flows or interventions."))
    end
    if any(r -> sc.reaction_kinds[r] === :entry, prob.report.active_reactions)
        throw(ArgumentError("`continuum_sellke(prob)` requires a closed population without entry/birth reactions."))
    end
    if any(r -> sc.reaction_kinds[r] === :general_rtc, prob.report.active_reactions)
        throw(ArgumentError("`continuum_sellke(prob)` does not support general multi-reactant/higher-order `:general_rtc` reactions."))
    end
    if _has_susceptibility_kernels(ad)
        throw(ArgumentError("`continuum_sellke(prob)` does not support `@susceptibility` waning immunity models; use `waning_flln`."))
    end
    prob.initial_condition === :fresh ||
        throw(ArgumentError("`continuum_sellke(prob)` requires `initial_condition = :fresh`; got `$(prob.initial_condition)`."))
    sus_dists, inf_dists = _get_cached_het_dists(prob.report)
    if any(!isnothing, sus_dists) || any(!isnothing, inf_dists)
        throw(ArgumentError("`continuum_sellke(prob)` does not auto-extract heterogeneous trait distributions; pass `susceptibility = ...` explicitly on a homogeneous model."))
    end
    if !isempty(_compile_driven_thresholds(prob.report))
        throw(ArgumentError("`continuum_sellke(prob)` requires standard Exp(1) driven Sellke thresholds (not custom `[threshold]` distributions)."))
    end
    length(sc.driven) == 1 ||
        throw(ArgumentError("`continuum_sellke(prob)` requires a single driven susceptible compartment; got $(length(sc.driven))."))

    s_idx = sc.driven[1]
    auto_specs = compile_autonomous_exits(prob.report)
    if any(sp -> sp.has_time_dep, values(auto_specs))
        throw(ArgumentError("`continuum_sellke(prob)` does not support enabling-time-dependent `~ Dist(t)` passage times."))
    end
    non_abs_auto = [a for a in sc.autonomous if haskey(auto_specs, a) && _is_active_auto_spec(auto_specs[a])]
    length(non_abs_auto) == 1 ||
        throw(ArgumentError("`continuum_sellke(prob)` requires a single non-absorbing autonomous infectious compartment (SIR/renewal); got $(length(non_abs_auto)). For multi-stage models use `deterministic_sellke(prob)` or `laplace_renewal_trajectory`."))

    i_idx = non_abs_auto[1]
    counter_set = Set(sc.counter_indices)
    S0 = Float64(prob.u0[s_idx])
    I0 = Float64(prob.u0[i_idx])
    N = sum(Float64(prob.u0[j]) for j in eachindex(prob.u0) if !(j in counter_set); init = 0.0)
    N > 0.0 || throw(ArgumentError("Total population N must be > 0."))

    # Extract per-susceptible infection hazard per infectious individual β_eff = λ(u) / (S * I)
    # and verify exact SIR stoichiometry, linearity in I, and S-invariance at constant N
    plan = _get_cached_driven_plan(prob.report, prob.exit_grouping)
    length(plan.groups) == 1 ||
        throw(ArgumentError("`continuum_sellke(prob)` requires a single driven exit group."))
    grp = plan.groups[1]
    length(grp.outcome_nets) == 1 ||
        throw(ArgumentError("`continuum_sellke(prob)` requires a single deterministic driven infection outcome."))
    drv_dest = grp.outcome_dests[1]
    drv_net = grp.outcome_nets[1]
    drv_dest == i_idx ||
        throw(ArgumentError("`continuum_sellke(prob)` requires the driven infection reaction to move `:$(ad.species_names[s_idx])` into `:$(ad.species_names[i_idx])` (got `:$(drv_dest === nothing ? :∅ : ad.species_names[drv_dest])`)."))
    for (sp, dn) in drv_net
        sp in counter_set && continue
        if !((sp == s_idx && dn == -1) || (sp == i_idx && dn == 1))
            throw(ArgumentError("`continuum_sellke(prob)` detected unsupported infection stoichiometry `$(ad.species_names[sp]) => $dn`."))
        end
    end

    # Prefer the absorbing destination of i_idx (e.g. R) over unrelated inert species (e.g. V)
    abs_sp = nothing
    sp_i_auto = get(auto_specs, i_idx, nothing)
    if sp_i_auto !== nothing
        for dests_v in (sp_i_auto.dest_idxs, sp_i_auto.branch_dest_idxs, sp_i_auto.ext_dest_idxs)
            for d_cand in dests_v
                if d_cand !== nothing && d_cand != s_idx && d_cand != i_idx && !(d_cand in counter_set) &&
                   (!haskey(auto_specs, d_cand) || !_is_active_auto_spec(auto_specs[d_cand]))
                    abs_sp = d_cand
                    break
                end
            end
            abs_sp !== nothing && break
        end
    end
    if abs_sp === nothing
        abs_sp = findfirst(k -> k != s_idx && k != i_idx && !(k in counter_set) &&
                                (!haskey(auto_specs, k) || !_is_active_auto_spec(auto_specs[k])),
                           1:length(ad.species))
    end
    # Keep inert non-counter absorbing species (e.g. V0 > 0) fixed at prob.u0 during hazard probes!
    u_inert_base = zeros(Float64, length(ad.species))
    N_inert = 0.0
    for k in eachindex(ad.species)
        (k == s_idx || k == i_idx || k == abs_sp || (k in counter_set)) && continue
        if !haskey(auto_specs, k) || !_is_active_auto_spec(auto_specs[k])
            u_inert_base[k] = Float64(prob.u0[k])
            N_inert += Float64(prob.u0[k])
        end
    end
    N_dyn = max(0.0, N - N_inert)
    R0_init = abs_sp !== nothing ? Float64(prob.u0[abs_sp]) : max(0.0, N_dyn - S0 - I0)
    u_probe = copy(u_inert_base)
    i_probe = 1.0
    if abs_sp !== nothing
        if 0.0 < N_dyn < 2.0
            i_probe = 0.5 * N_dyn
            u_probe[s_idx] = 0.5 * N_dyn
            u_probe[i_idx] = i_probe
            u_probe[abs_sp] = 0.0
        else
            u_probe[s_idx] = 1.0
            u_probe[i_idx] = 1.0
            u_probe[abs_sp] = max(0.0, N_dyn - 2.0)
        end
    else
        if 0.0 < N_dyn < 2.0
            i_probe = 0.5 * N_dyn
            u_probe[s_idx] = 0.5 * N_dyn
            u_probe[i_idx] = i_probe
        else
            u_probe[s_idx] = max(1.0, N_dyn - 1.0)
            u_probe[i_idx] = 1.0
        end
    end
    h_vals = zeros(Float64, length(plan.driven_rx_list))
    plan.driven_h_eval(h_vals, u_probe, prob.tspan[1])
    h_tot = sum(h_vals[p] for p in plan.grp_rx_pos[1]) / i_probe
    _verify_linear_sir_hazard(prob, plan, s_idx, i_idx, abs_sp, N,
                              Float64(prob.tspan[1]), h_tot, prob.u0,
                              "continuum_sellke"; u_inert_base = u_inert_base)
    # h_tot is per-capita hazard per susceptible when I = 1 (with inert species held at u0)
    β_macro = h_tot * N

    # Extract infectious dwell distribution and optional @infectivity kernel
    spec = auto_specs[i_idx]
    length(spec.dists) == 1 ||
        throw(ArgumentError("`continuum_sellke(prob)` requires a single autonomous exit distribution from the infectious compartment."))
    dwell_dist = spec.dists[1]
    # Verify autonomous exit leads to absorbing compartment (no SIRS re-entry to S)
    if !isempty(spec.dest_idxs) && spec.dest_idxs[1] == s_idx
        throw(ArgumentError("`continuum_sellke(prob)` requires an SIR/renewal model without direct re-entry to susceptible class."))
    end

    # Check for @infectivity kernel (handles both @sellke_network :infectivity_kernel_I and SpeciesSellkeSpec)
    inf_kernels = _get_cached_infectivity_kernels(prob.report)
    inf_fn = (inf_kernels !== nothing && haskey(inf_kernels, i_idx)) ? inf_kernels[i_idx] : nothing

    res = laplace_renewal_trajectory(susceptibility, β_macro, dwell_dist, prob.tspan;
                                     S0 = S0 / N, I0 = I0 / N, R0 = R0_init / N, dt = dt,
                                     infectivity = inf_fn)
    return (t = res.t,
            S = N .* res.S,
            I = N .* res.I,
            I_eff = N .* res.I_eff,
            R = N .* res.R,
            H = res.H,
            h_eff = res.h_eff,
            β_eff = β_macro,
            dwell_dist = dwell_dist)
end

# ---------------------------------------------------------------------------
# Randomized Quasi-Monte Carlo (QMC) Sellke Ensemble Estimator
# ---------------------------------------------------------------------------

"""
    QMCEnsembleResult

Result of [`qmc_ensemble`](@ref) Cranley–Patterson randomized Halton QMC estimation:
- `mean`: unbiased QMC estimate of `E[summary_fn(sol)]`
- `se`: standard error estimated across independent random shifts (`n_shifts`)
- `ci95`: 95% Student-`t` confidence interval across `n_shifts` random shifts (`df = n_shifts - 1`)
- `shift_means`: per-shift QMC means (length `n_shifts`)
- `values`: all `M` individual simulation summary values
- `n_samples`: total samples `M`
- `n_shifts`: number of independent Cranley–Patterson shifts
- `mc_se_equiv`: equivalent plain-MC standard error `std(values) / sqrt(M)`
- `vrf_vs_mc`: empirical variance reduction factor `(mc_se_equiv / se)^2`
"""
struct QMCEnsembleResult
    mean::Float64
    se::Float64
    ci95::Tuple{Float64, Float64}
    shift_means::Vector{Float64}
    values::Vector{Float64}
    n_samples::Int
    n_shifts::Int
    mc_se_equiv::Float64
    vrf_vs_mc::Float64
end

"""
    qmc_ensemble(prob::SellkeProblem, summary_fn, M::Integer;
                 alg = SellkeAuto(), n_shifts::Integer = 8,
                 seed::Integer = 1, max_qmc_dim::Integer = 32,
                 kwargs...) -> QMCEnsembleResult

Run a Cranley–Patterson randomized Halton QMC ensemble of `total = (M ÷ n_shifts) * n_shifts`
trajectories split across `n_shifts` independent random shifts (`m_per_shift = M ÷ n_shifts`
points per shift). Every shift produces an unbiased QMC estimate; `se^2` is an unbiased
estimator of `Var(mean)` across independent shifts, and `mc_se_equiv` / `vrf_vs_mc` provide
an internal plain-MC baseline computed from the pooled QMC replicate variance.
"""
function qmc_ensemble(prob::SellkeProblem, summary_fn, M::Integer;
                      alg = SellkeAuto(),
                      n_shifts::Integer = 8,
                      seed::Integer = 1,
                      max_qmc_dim::Integer = 32,
                      kwargs...)::QMCEnsembleResult
    Mf = Int(M)
    ns = Int(n_shifts)
    (ns >= 2 && Mf >= 2 * ns) ||
        throw(ArgumentError("qmc_ensemble requires n_shifts >= 2 and M >= 2 * n_shifts; got M=$Mf, n_shifts=$ns."))
    m_per = Mf ÷ ns
    total = m_per * ns
    for bad in (:noise, :seed, :replicate)
        if haskey(kwargs, bad)
            throw(ArgumentError("`qmc_ensemble` manages the randomized QMC noise tape internally and does not accept forwarded keyword `:$bad` in `kwargs...`."))
        end
    end
    resolved_alg = (alg isa SellkeAuto) ? _select_auto_alg(prob) : alg
    if !(resolved_alg isa AbstractSellkeAlgorithm) || resolved_alg isa DeterministicSellke || resolved_alg isa SellkeChainBinomial
        throw(ArgumentError("`qmc_ensemble` requires a stochastic Sellke solver that consumes `QMCSellkeNoise`; got `$(typeof(resolved_alg))`, which ignores the randomized QMC tape."))
    end
    n_founders, dwell_sub, n_classes = _infer_qmc_layout(prob)

    # R24-M20: Use exact Shewchuk summation so mixed-sign cancellation (e.g. [1e308, -1e308, 1, 1])
    # never loses small-magnitude residuals in shift means or SEs.
    @inline function _scaled_mean(xs::AbstractVector{Float64})::Float64
        n_x = length(xs)
        any(x -> !isfinite(x), xs) && return sum(xs) / Float64(n_x)
        s = _exact_sum_f64(collect(Float64, xs))
        if isfinite(s)
            return s / Float64(n_x)
        end
        s_sh = _exact_sum_f64(Float64[ldexp(x, -64) for x in xs])
        return ldexp(s_sh / Float64(n_x), 64)
    end
    @inline function _scaled_mean_se(xs::AbstractVector{Float64})::Tuple{Float64, Float64}
        n_x = length(xs)
        if any(x -> !isfinite(x), xs)
            return (sum(xs) / Float64(n_x), NaN)
        end
        m = _scaled_mean(xs)
        max_d = 0.0
        half_diff = false
        for x in xs
            d = abs(x - m)
            if !isfinite(d)
                half_diff = true
                break
            end
            d > max_d && (max_d = d)
        end
        if half_diff
            max_dh = maximum(abs(0.5 * x - 0.5 * m) for x in xs)
            max_dh == 0.0 && return (m, 0.0)
            ss = sum(((0.5 * x - 0.5 * m) / max_dh)^2 for x in xs)
            return (m, ldexp(max_dh * sqrt(ss / (Float64(n_x - 1) * Float64(n_x))), 1))
        end
        max_d == 0.0 && return (m, 0.0)
        ss = sum(((x - m) / max_d)^2 for x in xs)
        return (m, max_d * sqrt(ss / (Float64(n_x - 1) * Float64(n_x))))
    end

    shift_means = Vector{Float64}(undef, ns)
    all_vals = Vector{Float64}(undef, total)
    idx = 0
    for s in 1:ns
        # Non-zero shift seed per shift (supports arbitrary signed Integer seeds)
        sh_seed = ((seed % UInt64) * 0x9e3779b97f4a7c15) ⊻ UInt64(s) ⊻ 0x243f6a8885a308d3
        sh_seed == UInt64(0) && (sh_seed = UInt64(s))
        idx_start = idx + 1
        for r in 1:m_per
            noise = QMCSellkeNoise(r, sh_seed, max_qmc_dim, n_founders, dwell_sub, n_classes)
            sol = SciMLBase.solve(prob, resolved_alg; noise = noise, kwargs...)
            if sol.retcode !== SciMLBase.ReturnCode.Success
                throw(ErrorException("qmc_ensemble: simulation terminated early with retcode $(sol.retcode); increase `maxevents`."))
            end
            v = Float64(summary_fn(sol))
            idx += 1
            all_vals[idx] = v
        end
        shift_means[s] = _scaled_mean(@view all_vals[idx_start:idx])
    end

    est, se = _scaled_mean_se(shift_means)
    _, mc_se = _scaled_mean_se(all_vals)
    vrf = (!isfinite(se) || !isfinite(mc_se)) ? NaN :
          (se > 0.0 ? (mc_se / se)^2 : (mc_se == 0.0 ? 1.0 : Inf))
    t_crit = Float64(Distributions.quantile(Distributions.TDist(ns - 1), 0.975))
    return QMCEnsembleResult(est, se, (est - t_crit * se, est + t_crit * se),
                             shift_means, all_vals, total, ns, mc_se, vrf)
end
