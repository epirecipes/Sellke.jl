# ===========================================================================
# Non-Markovian Scaling-Limit Converters: Volterra FLLN & Stochastic Volterra FCLT
# (Pang & Pardoux 2022; Forien, Pang & Pardoux 2022–2025)
# ===========================================================================
#
# Provides exact non-Markovian large-N scaling limits directly from any
# well-mixed `@sellke_network` `SellkeProblem` (SIR, SEIR, multi-stage chains,
# `@branch` routing, competing risks, arbitrary Gamma/Weibull/LogNormal/Dirac
# dwells, and `@infectivity` kernels) WITHOUT Erlang phase-type approximation:
#   1. `to_volterra_flln(prob; dt)` — exact multi-compartment Kermack–McKendrick
#      renewal Fluid Law of Large Numbers (FLLN) with exact mass conservation.
#   2. `to_volterra_fclt(prob; dt, n_paths, seed)` — exact Gaussian-driven
#      Stochastic Volterra Integral Equation (SVIE) Functional Central Limit
#      Theorem (FCLT) fluctuation paths & pointwise 95% confidence bands around
#      the FLLN (capturing exact non-Markovian sojourn survival covariance
#      F̄(t)(1 - F̄(s)), which vanishes identically for Dirac dwells!).

"""
    VolterraFLLNSolution

Deterministic multi-compartment non-Markovian renewal FLLN trajectory returned by
[`to_volterra_flln`](@ref). Supports symbolic indexing `sol[:S]`, `sol[:E]`, `sol[:I]`,
`sol[:R]` and `sol[[:S, :I]]`.
"""
struct VolterraFLLNSolution
    t::Vector{Float64}
    u::Vector{Vector{Float64}}
    species_names::Vector{Symbol}
    driven_flux::Matrix{Float64}    # (n_steps × n_driven_rx) per-step deterministic reaction counts
    auto_influx::Matrix{Float64}    # (n_steps × n_species) per-step interior/midpoint influx into each compartment
    auto_influx_end::Matrix{Float64} # (n_steps × n_species) right-endpoint atomic influx arriving at exact t_n
    prob::SellkeProblem
    dt::Float64
end

function Base.getindex(sol::VolterraFLLNSolution, sym::Symbol)::Vector{Float64}
    idx = findfirst(==(sym), sol.species_names)
    idx === nothing && throw(KeyError(sym))
    return Float64[v[idx] for v in sol.u]
end

function Base.getindex(sol::VolterraFLLNSolution, syms::AbstractVector{Symbol})::Matrix{Float64}
    out = Matrix{Float64}(undef, length(sol.t), length(syms))
    for (j, s) in enumerate(syms)
        out[:, j] = sol[s]
    end
    return out
end

function Base.show(io::IO, sol::VolterraFLLNSolution)
    println(io, "VolterraFLLNSolution (steps=$(length(sol.t) - 1), dt=$(sol.dt), species=$(sol.species_names))")
    if !isempty(sol.u)
        finals = join(["$(sol.species_names[i])=$(round(sol.u[end][i]; digits=2))" for i in eachindex(sol.species_names)], ", ")
        println(io, "  Final state at t=$(round(sol.t[end]; digits=2)): $finals")
    end
end

"""
    VolterraFCLTSolution

Gaussian Stochastic Volterra Integral Equation (SVIE) FCLT fluctuation summary
returned by [`to_volterra_fclt`](@ref). Supports symbolic indexing `sol[:I]` returning
`(mean, sd, lo95, hi95)`.
"""
struct VolterraFCLTSolution
    t::Vector{Float64}
    flln::VolterraFLLNSolution
    species_names::Vector{Symbol}
    mean::Dict{Symbol, Vector{Float64}}
    sd::Dict{Symbol, Vector{Float64}}
    lo95::Dict{Symbol, Vector{Float64}}
    hi95::Dict{Symbol, Vector{Float64}}
    paths::Array{Float64, 3}        # (n_times × n_species × n_paths)
    n_paths::Int
end

function Base.getindex(sol::VolterraFCLTSolution, sym::Symbol)
    haskey(sol.mean, sym) || throw(KeyError(sym))
    return (mean = sol.mean[sym], sd = sol.sd[sym], lo95 = sol.lo95[sym], hi95 = sol.hi95[sym])
end

function Base.show(io::IO, sol::VolterraFCLTSolution)
    println(io, "VolterraFCLTSolution (steps=$(length(sol.t) - 1), n_paths=$(sol.n_paths), species=$(sol.species_names))")
    for s in sol.species_names
        m = sol.mean[s][end]; sd = sol.sd[s][end]
        println(io, "  $(rpad(string(s), 8)) at t=$(round(sol.t[end]; digits=2)): $(round(m; digits=2)) ± $(round(sd; digits=2))  (95% band: [$(round(sol.lo95[s][end]; digits=2)), $(round(sol.hi95[s][end]; digits=2))])")
    end
end

# Precompute per-autonomous-compartment survival & per-destination exit probability kernels
struct _AutoVolterraKernel
    sp_idx::Int
    dests::Vector{Int}                          # destination species index per outcome (0 for death/removal)
    dest_counters::Vector{Vector{Pair{Int, Int}}}  # counter increments per outcome (e.g. I --> R + C)
    S_init::Vector{Float64}                     # length n_steps + 1: F̄(d * h) for initial cohort
    S_mid::Vector{Float64}                      # length n_steps:     F̄((d - 0.5) * h) for cohort entering in step j
    p_init0::Vector{Float64}                    # length n_dests:     instantaneous t = 0 exit prob to outcome k (1 - S_init[1])
    p_init::Matrix{Float64}                     # (n_steps × n_dests): exit prob to outcome k in step d for initial cohort
    p_init_end::Matrix{Float64}                 # (n_steps × n_dests): right-endpoint atomic mass at exact age d * h
    p_mid::Matrix{Float64}                      # (n_steps × n_dests): exit prob to outcome k at lag d for cohort entering in step j
    K_init::Vector{Float64}                     # infectivity-weighted survival k(d * h) * S_init[d+1]
    K_init_end::Vector{Float64}                 # infectivity-weighted right-endpoint atomic mass at exact age d * h
    K_mid::Vector{Float64}                      # infectivity-weighted survival k((d - 0.5) * h) * S_mid[d]
    has_inf_kernel::Bool
end

@inline function _dist_surv_at(d::UnivariateDistribution, a::Float64)::Float64
    a < 0.0 && return 1.0
    return _safe_ccdf(d, a)
end

# R24-M21: Cancellation-free interval probability P(a0 < D <= a1) = F(a1) - F(a0) = S(a0) - S(a1)
@inline function _dist_interval_mass(d::UnivariateDistribution, a0::Float64, a1::Float64,
                                     s0::Float64, s1::Float64)::Float64
    a1 <= a0 && return 0.0
    if s0 >= 0.5 && s1 >= 0.5
        lf1 = _safe_logcdf(d, a1)
        isfinite(lf1) || return 0.0
        lf0 = a0 < 0.0 ? -Inf : _safe_logcdf(d, a0)
        if !isfinite(lf0)
            return clamp(exp(lf1), 0.0, 1.0)
        elseif lf0 < lf1
            return clamp(exp(lf1) * (-expm1(lf0 - lf1)), 0.0, 1.0)
        end
        return 0.0
    end
    diff = s0 - s1
    if s0 > 0.0 && diff > 1e-6 * s0
        return clamp(diff, 0.0, 1.0)
    end
    lc0 = a0 < 0.0 ? 0.0 : _safe_logccdf(d, a0)
    isfinite(lc0) || return 0.0
    lc1 = _safe_logccdf(d, a1)
    if !isfinite(lc1)
        return clamp(exp(lc0), 0.0, 1.0)
    elseif lc1 < lc0
        return clamp(exp(lc0) * (-expm1(lc1 - lc0)), 0.0, 1.0)
    end
    return 0.0
end

@inline function _is_purely_discrete_dist(d::UnivariateDistribution)::Bool
    d isa DiscreteUnivariateDistribution && return true
    if d isa Distributions.LocationScale
        Float64(d.σ) == 0.0 && return true
        return _is_purely_discrete_dist(d.ρ)
    elseif d isa Distributions.Truncated
        return _is_purely_discrete_dist(d.untruncated)
    elseif d isa Distributions.Censored
        return _is_purely_discrete_dist(d.uncensored)
    elseif d isa Distributions.MixtureModel
        return all(_is_purely_discrete_dist, Distributions.components(d))
    end
    return false
end

@inline function _has_discrete_atoms_dist(d::UnivariateDistribution)::Bool
    return _dist_has_atoms(d)
end

function _competing_interval_weights!(w::Vector{Float64},
                                      dists::Vector{UnivariateDistribution},
                                      a0::Float64, a1::Float64;
                                      include_zero::Bool = true)
    n_routes = length(dists)
    fill!(w, 0.0)
    a1 <= a0 && return nothing
    has_disc = any(_has_discrete_atoms_dist, dists)
    if !has_disc
        for r in 1:n_routes
            dr = dists[r]
            s0 = _dist_surv_at(dr, a0)
            s1 = _dist_surv_at(dr, a1)
            other = 1.0
            for l in 1:n_routes
                l == r && continue
                dl = dists[l]
                other *= 0.5 * (_dist_surv_at(dl, a0) + _dist_surv_at(dl, a1))
            end
            dm_r = _dist_interval_mass(dr, a0, a1, s0, s1)
            w[r] = dm_r * other
        end
        return nothing
    end

    # Per-component exact interval atom mass matching `_dist_surv_at` drop semantics on (a0, a1]
    @inline function _atom_interval_prob_volterra(d::UnivariateDistribution, ta::Float64,
                                                  a0::Float64, a1::Float64, include_zero::Bool)::Float64
        if d isa Distributions.MixtureModel
            ps = Distributions.probs(d)
            cs = Distributions.components(d)
            acc = 0.0
            @inbounds for i in eachindex(cs)
                pi = Float64(ps[i])
                pi > 0.0 && (acc += pi * _atom_interval_prob_volterra(cs[i], ta, a0, a1, include_zero))
            end
            return clamp(acc, 0.0, 1.0)
        elseif d isa Distributions.Truncated
            lo = _bound_lo(d.lower); hi = _bound_hi(d.upper)
            (ta < lo || ta > hi) && return 0.0
            tp = _trunc_total_mass(d)
            if tp > 1e-200
                return clamp(_atom_interval_prob_volterra(d.untruncated, ta, a0, a1, include_zero) / tp, 0.0, 1.0)
            end
            in_direct = (ta <= a1) && ((a0 == 0.0 && include_zero) ? (ta >= 0.0) : (ta > a0))
            in_direct || return 0.0
            return clamp(_atom_prob_comp(d, ta), 0.0, 1.0)
        elseif d isa Distributions.Censored
            lo_c = _bound_lo(d.lower); hi_c = _bound_hi(d.upper)
            p = 0.0
            in_direct = (ta <= a1) && ((a0 == 0.0 && include_zero) ? (ta >= 0.0) : (ta > a0))
            if isfinite(lo_c) && ta == lo_c && in_direct
                p += _safe_cdf(d.uncensored, lo_c)
            end
            if isfinite(hi_c) && ta == hi_c && in_direct
                p += (hi_c > lo_c ? _surv_inclusive_comp(d.uncensored, hi_c) : _safe_ccdf(d.uncensored, hi_c))
            end
            if ta > lo_c && ta < hi_c && _dist_has_atoms(d.uncensored)
                p += _atom_interval_prob_volterra(d.uncensored, ta, a0, a1, include_zero)
            end
            return clamp(p, 0.0, 1.0)
        elseif d isa Distributions.LocationScale
            μ_ls = Float64(d.μ); σ_ls = Float64(d.σ)
            if σ_ls == 0.0
                return (ta == μ_ls && μ_ls <= a1 && ((a0 == 0.0 && include_zero) ? (μ_ls >= 0.0) : (μ_ls > a0))) ? 1.0 : 0.0
            end
            p_at = _atom_prob_comp(d, ta)
            p_at <= 0.0 && return 0.0
            u_a = _affine_inv_snap(ta, μ_ls, σ_ls, d.ρ)
            u_1 = _affine_inv_snap(a1, μ_ls, σ_ls, d.ρ)
            u_0 = _affine_inv_snap(a0, μ_ls, σ_ls, d.ρ)
            if σ_ls > 0.0
                fired_1 = (u_a <= u_1)
                fired_0 = (a0 == 0.0 && include_zero) ? (ta < 0.0) : (u_a <= u_0)
                return (fired_1 && !fired_0) ? p_at : 0.0
            else
                fired_1 = (u_a >= u_1)
                fired_0 = (a0 == 0.0 && include_zero) ? (ta < 0.0) : (u_a >= u_0)
                return (fired_1 && !fired_0) ? p_at : 0.0
            end
        end
        in_direct = (ta <= a1) && ((a0 == 0.0 && include_zero) ? (ta >= 0.0) : (ta > a0))
        return in_direct ? _atom_prob_comp(d, ta) : 0.0
    end

    tol_a1 = 16.0 * eps(max(abs(a1), 0.0))
    raw_atoms = Float64[]
    _collect_discrete_atoms!(raw_atoms, dists, a1 + tol_a1)
    atoms = Float64[]
    for ta in raw_atoms
        in_interval = false
        for dr in dists
            if _atom_interval_prob_volterra(dr, ta, a0, a1, include_zero) > 0.0
                in_interval = true
                break
            end
        end
        in_interval && push!(atoms, ta)
    end
    sort!(atoms)
    unique!(atoms)

    # 1. Exact discrete/Dirac/Censored atom winning probabilities with first-index tie-breaking matching runtime `<`
    for ta in atoms
        for k in 1:n_routes
            pk = _atom_interval_prob_volterra(dists[k], ta, a0, a1, include_zero)
            pk <= 0.0 && continue
            for j in 1:n_routes
                j == k && continue
                pk *= (j < k) ? _surv_strict_comp(dists[j], ta) : _surv_inclusive_comp(dists[j], ta)
                pk == 0.0 && break
            end
            w[k] += pk
        end
    end

    # 2. Continuous-route exit mass on each open subinterval between discrete atoms
    knots = Float64[a0]
    for ta in atoms
        ta_k = clamp(ta, a0, a1)
        ta_k > knots[end] && push!(knots, ta_k)
    end
    a1 > knots[end] && push!(knots, a1)
    for ki in 1:(length(knots) - 1)
        lo_k = knots[ki]
        hi_k = knots[ki + 1]
        hi_k <= lo_k && continue
        mid_k = _safe_midpoint(lo_k, hi_k)
        # Purely discrete survival is constant on (lo_k, hi_k)
        disc_surv = 1.0
        for j in 1:n_routes
            _is_purely_discrete_dist(dists[j]) || continue
            disc_surv *= _surv_strict_comp(dists[j], mid_k)
            disc_surv == 0.0 && break
        end
        disc_surv == 0.0 && continue
        for r in 1:n_routes
            _is_purely_discrete_dist(dists[r]) && continue
            s0 = _surv_strict_comp(dists[r], lo_k)
            s1 = _surv_inclusive_comp(dists[r], hi_k)
            other = disc_surv
            for l in 1:n_routes
                (l == r || _is_purely_discrete_dist(dists[l])) && continue
                other *= 0.5 * (_surv_strict_comp(dists[l], lo_k) + _surv_inclusive_comp(dists[l], hi_k))
            end
            dm_r = max(0.0, s0 - s1)
            if dm_r == 0.0 && !_dist_has_atoms(dists[r])
                dm_r = _dist_interval_mass(dists[r], lo_k, hi_k, s0, s1)
            end
            w[r] += dm_r * other
        end
    end
    return nothing
end

function _build_auto_volterra_kernel(sp_idx::Int, spec::CompiledAutonomousExit,
                                     n_steps::Int, h::Float64,
                                     inf_fn, ad::AdaptedSystem,
                                     counter_set::Set{Int};
                                     t_span::Float64 = n_steps * h)::Union{Nothing, _AutoVolterraKernel}
    # Determine effective routes (dists, weights, dests, rx_idxs)
    is_branch = (spec.policy === :branching) || !isempty(spec.branch_probs)
    dists = is_branch ? spec.branch_dists : spec.dists
    dest_raw = is_branch ? spec.branch_dest_idxs : spec.dest_idxs
    rx_raw = is_branch ? spec.branch_rx_idxs : spec.rx_idxs
    probs = is_branch ? spec.branch_probs : ones(Float64, length(dists))
    a_grid = collect(Float64, range(0.0, t_span; length = n_steps + 1))
    a_mid = [_safe_midpoint(a_grid[d], a_grid[d + 1]) for d in 1:n_steps]
    if isempty(dists)
        inf_fn === nothing && return nothing
        S_init = ones(Float64, n_steps + 1)
        S_mid  = ones(Float64, n_steps)
        K_init = Float64[max(0.0, Float64(inf_fn(a_grid[d + 1]))) for d in 0:n_steps]
        K_mid  = Float64[max(0.0, Float64(inf_fn(a_mid[d]))) for d in 1:n_steps]
        return _AutoVolterraKernel(sp_idx, Int[], Vector{Pair{Int, Int}}[], S_init, S_mid,
                                   Float64[], zeros(Float64, n_steps, 0), zeros(Float64, n_steps, 0), zeros(Float64, n_steps, 0),
                                   K_init, zeros(Float64, n_steps), K_mid, true)
    end

    n_routes = length(dists)
    dests_clean = Int[d === nothing ? 0 : Int(d) for d in dest_raw]
    route_counters = Vector{Vector{Pair{Int, Int}}}(undef, n_routes)
    for r in 1:n_routes
        cs = Pair{Int, Int}[]
        if r <= length(rx_raw) && !isempty(counter_set)
            for (si, dn) in ad.reactions[rx_raw[r]].net
                if si in counter_set && dn != 0
                    push!(cs, si => dn)
                end
            end
            sort!(cs; by = first)
        end
        route_counters[r] = cs
    end
    uniq_outcomes = Tuple{Int, Vector{Pair{Int, Int}}}[]
    route_to_dest = Vector{Int}(undef, n_routes)
    for r in 1:n_routes
        key = (dests_clean[r], route_counters[r])
        found = findfirst(==(key), uniq_outcomes)
        if found === nothing
            push!(uniq_outcomes, key)
            route_to_dest[r] = length(uniq_outcomes)
        else
            route_to_dest[r] = found
        end
    end
    uniq_dests = Int[o[1] for o in uniq_outcomes]
    uniq_counters = Vector{Pair{Int, Int}}[o[2] for o in uniq_outcomes]
    n_dest = length(uniq_dests)

    S_init = Vector{Float64}(undef, n_steps + 1)
    S_mid  = Vector{Float64}(undef, n_steps)
    p_init0 = zeros(Float64, n_dest)
    p_init = zeros(Float64, n_steps, n_dest)
    p_init_end = zeros(Float64, n_steps, n_dest)
    p_mid  = zeros(Float64, n_steps, n_dest)

    if is_branch || n_routes == 1
        # Exact mixture of routes (each route j has probability probs[j] and dwell dists[j])
        S_init .= 0.0
        S_mid  .= 0.0
        for r in 1:n_routes
            dr = dists[r]
            pr = Float64(probs[r])
            dk = route_to_dest[r]
            has_at_r = _dist_has_atoms(dr)
            si_r = [_dist_surv_at(dr, a_grid[d + 1]) for d in 0:n_steps]
            sm_r = [_dist_surv_at(dr, a_mid[d]) for d in 1:n_steps]
            p_init0[dk] += pr * clamp(exp(_safe_logcdf(dr, 0.0)), 0.0, 1.0)
            @inbounds for d in 0:n_steps
                S_init[d + 1] += pr * si_r[d + 1]
            end
            @inbounds for d in 1:n_steps
                S_mid[d] += pr * sm_r[d]
                dp_i = pr * _dist_interval_mass(dr, a_grid[d], a_grid[d + 1], si_r[d], si_r[d + 1])
                p_init[d, dk] += dp_i
                if has_at_r && dp_i > 0.0
                    p_end = pr * _atom_prob_comp(dr, a_grid[d + 1])
                    p_init_end[d, dk] += min(dp_i, p_end)
                end
                dp_m = d == 1 ? (pr * clamp(exp(_safe_logcdf(dr, a_mid[1])), 0.0, 1.0)) :
                                (pr * _dist_interval_mass(dr, a_mid[d - 1], a_mid[d], sm_r[d - 1], sm_r[d]))
                p_mid[d, dk] += dp_m
            end
        end
    else
        # Competing risks: S(a) = ∏_r F̄_r(a); exact Dirac ordering + midpoint continuous product rule
        si_mat = [_dist_surv_at(dists[r], a_grid[d + 1]) for d in 0:n_steps, r in 1:n_routes]
        sm_mat = [_dist_surv_at(dists[r], a_mid[d]) for d in 1:n_steps, r in 1:n_routes]
        for d in 0:n_steps
            S_init[d + 1] = prod(@view si_mat[d + 1, :])
        end
        if S_init[1] < 1.0
            surv_before = 1.0
            for r in 1:n_routes
                s0_r = si_mat[1, r]
                p_init0[route_to_dest[r]] += surv_before * max(0.0, 1.0 - s0_r)
                surv_before *= s0_r
            end
        end
        w_i = zeros(Float64, n_routes)
        w_m = zeros(Float64, n_routes)
        any_atom_c = any(_dist_has_atoms, dists)
        for d in 1:n_steps
            S_mid[d] = prod(@view sm_mat[d, :])
            # R27-M7: Exact telescoping interval mass ∏ s0_r - ∏ s1_r = ∑_r (∏_{j<r} s1_j) dm_r (∏_{j>r} s0_j)
            # preserves tiny competing exit masses without 1-ULP cancellation or double-counting.
            tot_i = 0.0
            tot_m = 0.0
            @inbounds for r in 1:n_routes
                dm_ir = _dist_interval_mass(dists[r], a_grid[d], a_grid[d + 1], si_mat[d, r], si_mat[d + 1, r])
                if dm_ir > 0.0
                    p_other_i = 1.0
                    for j in 1:(r - 1)
                        p_other_i *= si_mat[d + 1, j]
                    end
                    for j in (r + 1):n_routes
                        p_other_i *= si_mat[d, j]
                    end
                    tot_i += dm_ir * p_other_i
                end
                dm_mr = d == 1 ? clamp(exp(_safe_logcdf(dists[r], a_mid[1])), 0.0, 1.0) :
                                 _dist_interval_mass(dists[r], a_mid[d - 1], a_mid[d], sm_mat[d - 1, r], sm_mat[d, r])
                if dm_mr > 0.0
                    p_other_m = 1.0
                    for j in 1:(r - 1)
                        p_other_m *= sm_mat[d, j]
                    end
                    if d > 1
                        for j in (r + 1):n_routes
                            p_other_m *= sm_mat[d - 1, j]
                        end
                    end
                    tot_m += dm_mr * p_other_m
                end
            end

            _competing_interval_weights!(w_i, dists, a_grid[d], a_grid[d + 1]; include_zero = false)
            a0_m = d == 1 ? 0.0 : a_mid[d - 1]
            _competing_interval_weights!(w_m, dists, a0_m, a_mid[d]; include_zero = true)
            sw_i = sum(w_i); sw_m = sum(w_m)
            if tot_i > 1e-12 && sw_i <= 0.0
                throw(ErrorException("Volterra competing-clock weights vanished despite positive initial-cohort exit mass ($tot_i) on [$(a_grid[d]), $(a_grid[d + 1])]."))
            end
            if tot_m > 1e-12 && sw_m <= 0.0
                throw(ErrorException("Volterra competing-clock weights vanished despite positive midpoint exit mass ($tot_m) on [$a0_m, $(a_mid[d])]."))
            end
            a_end = a_grid[d + 1]
            for r in 1:n_routes
                dk = route_to_dest[r]
                if sw_i > 0.0
                    dp_ir = tot_i * (w_i[r] / sw_i)
                    p_init[d, dk] += dp_ir
                    if any_atom_c && dp_ir > 0.0
                        pa_r = _atom_prob_comp(dists[r], a_end)
                        if pa_r > 0.0
                            p_win_end = pa_r
                            for j in 1:(r - 1)
                                p_win_end *= _safe_ccdf(dists[j], a_end)
                            end
                            for j in (r + 1):n_routes
                                p_win_end *= _surv_inclusive_comp(dists[j], a_end)
                            end
                            p_init_end[d, dk] += min(dp_ir, p_win_end)
                        end
                    end
                end
                if sw_m > 0.0
                    p_mid[d, dk] += tot_m * (w_m[r] / sw_m)
                end
            end
        end
    end

    has_ik = inf_fn !== nothing
    K_init = Vector{Float64}(undef, n_steps + 1)
    K_init_end = Vector{Float64}(undef, n_steps)
    K_mid  = Vector{Float64}(undef, n_steps)
    if has_ik
        for d in 0:n_steps
            K_init[d + 1] = max(0.0, Float64(inf_fn(a_grid[d + 1]))) * S_init[d + 1]
        end
        for d in 1:n_steps
            pe_sum = sum(@view p_init_end[d, :])
            K_init_end[d] = pe_sum > 0.0 ? (max(0.0, Float64(inf_fn(a_grid[d + 1]))) * pe_sum) : 0.0
            K_mid[d] = max(0.0, Float64(inf_fn(a_mid[d]))) * S_mid[d]
        end
    else
        copyto!(K_init, S_init)
        for d in 1:n_steps
            K_init_end[d] = sum(@view p_init_end[d, :])
        end
        copyto!(K_mid, S_mid)
    end

    return _AutoVolterraKernel(sp_idx, uniq_dests, uniq_counters, S_init, S_mid, p_init0, p_init, p_init_end, p_mid,
                               K_init, K_init_end, K_mid, has_ik)
end

function _volterra_ineligible_reason(prob::SellkeProblem)::Union{Nothing, String}
    t0, t1 = prob.tspan
    (isfinite(t0) && isfinite(t1) && t1 > t0) ||
        return "Volterra FLLN/FCLT converters require a finite positive time horizon `tspan = (t0, t1)` with `t1 > t0`; got `$(prob.tspan)`."
    _has_problem_flow(prob) &&
        return "Volterra FLLN/FCLT converters do not support `@flow` / `ContinuousFlow` models; use `SellkeHybrid`."
    _has_problem_interventions(prob) &&
        return "Volterra FLLN/FCLT converters do not currently support time-scheduled `@interventions`; use `SellkeHybrid`."
    prob.initial_condition === :fresh ||
        return "Volterra FLLN/FCLT converters require `initial_condition = :fresh`; got `$(prob.initial_condition)`."
    report = prob.report
    (report.level === :final_size || report.level === :trajectory) ||
        return "Volterra FLLN/FCLT converters require a Level-1 or Level-2 Sellke model; got level `:$(report.level)`."
    sc = report.structural
    ad = sc.adapted
    any(r -> sc.reaction_kinds[r] === :entry, report.active_reactions) &&
        return "Volterra FLLN/FCLT converters currently require a closed population without entry/birth reactions."
    _has_susceptibility_kernels(ad) &&
        return "Volterra FLLN/FCLT converters do not support `@susceptibility` waning immunity kernels; use `waning_flln`."
    sus_dists, inf_dists = _get_cached_het_dists(report)
    (any(!isnothing, sus_dists) || any(!isnothing, inf_dists)) &&
        return "Volterra FLLN/FCLT converters do not support individual susceptibility/infectivity heterogeneity; use `laplace_renewal_trajectory`."
    !isempty(_compile_driven_thresholds(report)) &&
        return "Volterra FLLN/FCLT converters require standard Exp(1) driven Sellke thresholds (not custom `[threshold]` distributions)."
    inf_kernels = _get_cached_infectivity_kernels(report)
    if inf_kernels !== nothing && any(s -> haskey(inf_kernels, s), sc.driven)
        return "Volterra FLLN/FCLT converters do not support `@infectivity` kernels on driven compartments; use `SellkeHybrid`."
    end
    auto_specs = compile_autonomous_exits(report)
    for (_, spec) in auto_specs
        if spec.has_time_dep
            return "Volterra FLLN/FCLT converters do not support enabling-time-dependent `~ Dist(t)` dwells."
        end
        if spec.policy === :composite && !isempty(spec.ext_dists)
            return "Volterra FLLN/FCLT converters do not currently support `:composite` autonomous exits with external competing risks."
        end
        if spec.policy === :competing && length(spec.dists) > 1
            atom_vals = Float64[]
            for d in spec.dists
                if d isa Dirac
                    push!(atom_vals, Float64(d.value))
                elseif d isa LogNormal && Float64(d.σ) == 0.0
                    push!(atom_vals, exp(Float64(d.μ)))
                end
            end
            if length(atom_vals) > length(unique(atom_vals))
                return "Volterra FLLN/FCLT converters do not support competing degenerate point-mass exits with coincident atoms (tie-breaking depends on reaction order)."
            end
        end
    end
    return nothing
end

function _validate_volterra_prob(prob::SellkeProblem)
    reason = _volterra_ineligible_reason(prob)
    reason === nothing || throw(ArgumentError(reason))
    return nothing
end

"""
    can_convert_volterra(prob::SellkeProblem) -> Bool

Return `true` if `prob` satisfies the structural Volterra scaling-limit eligibility
criteria for [`to_volterra_flln`](@ref) (well-mixed, no heterogeneity/interventions/flows).
Note that [`to_volterra_fclt`](@ref) additionally requires an acyclic autonomous
compartment graph (DAG).
"""
function can_convert_volterra(prob::SellkeProblem)::Bool
    return _volterra_ineligible_reason(prob) === nothing
end

function _extract_volterra_setup(prob::SellkeProblem, dt::Real)
    _validate_volterra_prob(prob)
    t0, t1 = prob.tspan
    dtf = Float64(dt)
    (isfinite(dtf) && dtf > 0.0 && t1 > t0) ||
        throw(ArgumentError("Requires finite dt > 0 and tspan[2] > tspan[1]."))

    n_steps = max(1, ceil(Int, (t1 - t0) / dtf))
    t_span = t1 - t0
    h = t_span / n_steps
    ts = collect(Float64, range(t0, t1; length = n_steps + 1))

    sc = prob.report.structural
    ad = sc.adapted
    n_sp = length(ad.species)
    plan = _get_cached_driven_plan(prob.report, prob.exit_grouping)
    auto_specs = compile_autonomous_exits(prob.report)
    inf_kernels = _get_cached_infectivity_kernels(prob.report)

    # Build kernels for all active autonomous compartments (including compartments made autonomous by Pass-2 zero-rate pruning)
    counter_set = Set(sc.counter_indices)
    kernels = Dict{Int, _AutoVolterraKernel}()
    for a in plan.active_auto
        haskey(auto_specs, a) || continue
        inf_fn = (inf_kernels !== nothing && haskey(inf_kernels, a)) ? inf_kernels[a] : nothing
        k = _build_auto_volterra_kernel(a, auto_specs[a], n_steps, h, inf_fn, ad, counter_set; t_span = t_span)
        k !== nothing && (kernels[a] = k)
    end
    # Topological sort of autonomous compartments so upstream stages (e.g. E) precede downstream (e.g. Ia, Is)
    raw_auto = sort!(collect(keys(kernels)))
    auto_set = Set(raw_auto)
    indeg = Dict{Int, Int}(a => 0 for a in raw_auto)
    adj = Dict{Int, Vector{Int}}(a => Int[] for a in raw_auto)
    for a in raw_auto
        for d in kernels[a].dests
            if d in auto_set && d != a
                push!(adj[a], d)
                indeg[d] += 1
            end
        end
    end
    auto_list = Int[]
    queue = sort!([a for a in raw_auto if indeg[a] == 0])
    while !isempty(queue)
        u = popfirst!(queue)
        push!(auto_list, u)
        for v in adj[u]
            indeg[v] -= 1
            if indeg[v] == 0
                push!(queue, v)
            end
        end
    end
    # Append any remaining cyclic autonomous nodes cleanly
    for a in raw_auto
        if !(a in auto_list)
            push!(auto_list, a)
        end
    end
    is_active_auto = falses(n_sp)
    for a in auto_list
        is_active_auto[a] = true
    end

    return (t0 = t0, t1 = t1, n_steps = n_steps, h = h, ts = ts,
            sc = sc, ad = ad, n_sp = n_sp, plan = plan,
            kernels = kernels, auto_list = auto_list, is_active_auto = is_active_auto)
end

function _apply_volterra_init0(u0_raw::Vector{Float64},
                               auto_list::Vector{Int},
                               kernels::Dict{Int, _AutoVolterraKernel},
                               is_active_auto::BitVector)
    u0_f = copy(u0_raw)
    u_cur = copy(u0_raw)
    any_zero = any(a -> kernels[a].S_init[1] < 1.0, auto_list)
    any_zero || return (u0_f = u0_f, u_cur = u_cur)

    n_auto = length(auto_list)
    auto_pos = Dict{Int, Int}(a => idx for (idx, a) in enumerate(auto_list))
    A0 = Matrix{Float64}(I, n_auto, n_auto)
    for (src_i, a) in enumerate(auto_list)
        k = kernels[a]
        for (di, dest) in enumerate(k.dests)
            if dest > 0 && haskey(auto_pos, dest)
                A0[auto_pos[dest], src_i] -= k.p_init0[di]
            end
        end
    end
    abs(det(A0)) > 1e-12 ||
        throw(ArgumentError("to_volterra_flln: instantaneous t = 0 zero-duration autonomous cycle has singular routing matrix (det=$(det(A0)))."))
    rhs0 = Float64[u0_raw[a] for a in auto_list]
    x0 = A0 \ rhs0
    for (src_i, a) in enumerate(auto_list)
        k = kernels[a]
        xa = max(0.0, x0[src_i])
        u0_f[a] = xa
        u_cur[a] = xa * k.S_init[1]
        for (di, dest) in enumerate(k.dests)
            out0 = xa * k.p_init0[di]
            out0 > 0.0 || continue
            if dest > 0 && !is_active_auto[dest]
                u_cur[dest] += out0
            end
            for (c_sp, dn) in k.dest_counters[di]
                u_cur[c_sp] += Float64(dn) * out0
            end
        end
    end
    return (u0_f = u0_f, u_cur = u_cur)
end

function _solve_volterra_flln(prob::SellkeProblem, st)
    n_steps, h, ts, n_sp = st.n_steps, st.h, st.ts, st.n_sp
    plan = st.plan
    ad = st.ad
    kernels = st.kernels
    auto_list = st.auto_list
    is_active_auto = st.is_active_auto

    n_drx = length(plan.driven_rx_list)
    has_wd = any(!=(0), plan.het_rx_mode)
    h_buf = zeros(Float64, n_drx)
    h_alt_buf = has_wd ? zeros(Float64, n_drx) : Float64[]

    u_out = Vector{Vector{Float64}}(undef, n_steps + 1)
    init0 = _apply_volterra_init0(Float64.(prob.u0), auto_list, kernels, is_active_auto)
    u0_f = init0.u0_f
    u_cur = init0.u_cur
    u_eff = copy(u_cur)
    u_out[1] = copy(u_cur)

    # Initialize effective count for @infectivity kernels at t0
    for a in auto_list
        k = kernels[a]
        if k.has_inf_kernel
            u_eff[a] = u0_f[a] * k.K_init[1]
        end
    end

    # Detect whether autonomous graph has any cycle requiring exact within-step linear solve
    auto_pos = Dict{Int, Int}(a => idx for (idx, a) in enumerate(auto_list))
    has_auto_cycle = any(a -> any(dest -> haskey(auto_pos, dest) && auto_pos[dest] <= auto_pos[a],
                                  kernels[a].dests), auto_list)
    n_auto = length(auto_list)
    lu_cyc = nothing
    lu_cyc_end = nothing
    rhs_cyc = has_auto_cycle ? Vector{Float64}(undef, n_auto) : Float64[]
    rhs_cyc_end = has_auto_cycle ? Vector{Float64}(undef, n_auto) : Float64[]
    if has_auto_cycle
        A_cyc = Matrix{Float64}(I, n_auto, n_auto)
        A_cyc_end = Matrix{Float64}(I, n_auto, n_auto)
        has_zero_cycle_edge = false
        for (src_i, a) in enumerate(auto_list)
            k = kernels[a]
            for (di, dest) in enumerate(k.dests)
                if dest > 0 && haskey(auto_pos, dest)
                    A_cyc[auto_pos[dest], src_i] -= k.p_mid[1, di]
                    if k.p_init0[di] > 0.0
                        A_cyc_end[auto_pos[dest], src_i] -= k.p_init0[di]
                        has_zero_cycle_edge = true
                    end
                end
            end
        end
        abs(det(A_cyc)) > 1e-12 ||
            throw(ArgumentError("to_volterra_flln: autonomous cycle dwell is far shorter than dt=$h (singular within-step matrix det=$(det(A_cyc))); reduce `dt` to resolve the cycle timescale."))
        lu_cyc = lu(A_cyc)
        if has_zero_cycle_edge
            abs(det(A_cyc_end)) > 1e-12 ||
                throw(ArgumentError("to_volterra_flln: instantaneous zero-dwell autonomous cycle is singular (det=$(det(A_cyc_end)))."))
            lu_cyc_end = lu(A_cyc_end)
        end
    end
    driven_auto_in = zeros(Float64, n_sp)
    nonauto_base = zeros(Float64, n_sp)

    driven_flux = zeros(Float64, n_steps, n_drx)
    auto_influx = zeros(Float64, n_steps, n_sp)
    auto_influx_end = zeros(Float64, n_steps, n_sp)

    for n in 1:n_steps
        t_mid = ts[n] + 0.5 * h

        # 2-pass midpoint predictor-corrector for O(h^2) accuracy & exact machine-precision mass conservation
        u_eval_raw = u_cur
        u_eval_eff = u_eff
        u_next = copy(u_cur)
        u_eff_next = copy(u_cur)
        d_rx = zeros(Float64, n_drx)
        src_inflow = zeros(Float64, n_sp)

        for pc in 1:2
            if n_drx > 0
                if has_wd
                    _eval_driven_hazards_het!(h_buf, h_alt_buf, plan.driven_h_eval,
                                              plan.driven_het_base_eval, plan.het_rx_mode,
                                              u_eval_raw, u_eval_eff, t_mid)
                else
                    plan.driven_h_eval(h_buf, u_eval_raw, t_mid)
                end
            end

            fill!(d_rx, 0.0)
            src_max_rate = Dict{Int, Float64}()
            for g in eachindex(plan.groups)
                src_sp = plan.groups[g].src_sp
                rm = get(src_max_rate, src_sp, 0.0)
                for pos in plan.grp_rx_pos[g]
                    hr = max(0.0, h_buf[pos])
                    hr > rm && (rm = hr)
                end
                src_max_rate[src_sp] = rm
            end
            src_scaled_sum = Dict{Int, Float64}()
            for g in eachindex(plan.groups)
                src_sp = plan.groups[g].src_sp
                rm = get(src_max_rate, src_sp, 0.0)
                rm > 0.0 || continue
                rs = 0.0
                if isinf(rm)
                    for pos in plan.grp_rx_pos[g]
                        isinf(h_buf[pos]) && h_buf[pos] > 0.0 && (rs += 1.0)
                    end
                else
                    for pos in plan.grp_rx_pos[g]
                        rs += max(0.0, h_buf[pos]) / rm
                    end
                end
                src_scaled_sum[src_sp] = get(src_scaled_sum, src_sp, 0.0) + rs
            end
            for g in eachindex(plan.groups)
                src_sp = plan.groups[g].src_sp
                rm = get(src_max_rate, src_sp, 0.0)
                rs = get(src_scaled_sum, src_sp, 0.0)
                in_sp = src_inflow[src_sp]
                (rm > 0.0 && rs > 0.0 && (u_cur[src_sp] > 0.0 || in_sp > 0.0)) || continue
                rh = isinf(rm) ? Inf : (rs * (rm * h))
                ex1 = -expm1(-rh)
                in_frac = rh < 1e-6 ? (0.5 * rh - (rh * rh) / 6.0) : (isinf(rh) ? 1.0 : (1.0 - ex1 / rh))
                tot_out = u_cur[src_sp] * ex1 + in_sp * in_frac
                if isinf(rm)
                    for pos in plan.grp_rx_pos[g]
                        d_rx[pos] = (isinf(h_buf[pos]) && h_buf[pos] > 0.0) ? (tot_out / rs) : 0.0
                    end
                else
                    for pos in plan.grp_rx_pos[g]
                        hr = max(0.0, h_buf[pos])
                        d_rx[pos] = tot_out * ((hr / rm) / rs)
                    end
                end
            end
            for pos in 1:n_drx
                driven_flux[n, pos] = d_rx[pos]
            end

            # Accumulate driven-reaction contributions to step-n influx and non-autonomous states
            for sp in 1:n_sp
                driven_auto_in[sp] = 0.0
                nonauto_base[sp] = u_cur[sp]
            end
            for pos in 1:n_drx
                flux = d_rx[pos]
                flux == 0.0 && continue
                rx = ad.reactions[plan.driven_rx_list[pos]]
                for (sp, c) in rx.net
                    if is_active_auto[sp]
                        if c > 0
                            driven_auto_in[sp] += c * flux
                        end
                    else
                        nonauto_base[sp] += c * flux
                    end
                end
            end

            # Solve step-n autonomous influx, keeping right-endpoint atomic arrivals at exact t_n
            # (`auto_influx_end`) separate from interior/midpoint arrivals (`auto_influx`) so newly
            # entered endpoint cohorts start at age 0 rather than being prematurely aged by S_mid[1] (R27-H8).
            if !has_auto_cycle
                for sp in 1:n_sp
                    auto_influx[n, sp] = driven_auto_in[sp]
                    auto_influx_end[n, sp] = 0.0
                end
                for a in auto_list
                    k = kernels[a]
                    u0a = u0_f[a]
                    for (di, dest) in enumerate(k.dests)
                        dest > 0 && is_active_auto[dest] || continue
                        p_i = k.p_init[n, di]
                        p_e = k.p_init_end[n, di]
                        out_int = u0a * max(0.0, p_i - p_e)
                        out_end = u0a * p_e
                        @inbounds for j in 1:(n - 1)
                            out_int += auto_influx[j, a] * k.p_mid[n - j + 1, di]
                            ej = auto_influx_end[j, a]
                            if ej != 0.0
                                lag = n - j
                                p_il = k.p_init[lag, di]
                                p_el = k.p_init_end[lag, di]
                                out_int += ej * max(0.0, p_il - p_el)
                                out_end += ej * p_el
                            end
                        end
                        out_int += auto_influx[n, a] * k.p_mid[1, di]
                        out_end += auto_influx_end[n, a] * k.p_init0[di]
                        auto_influx[n, dest] += out_int
                        auto_influx_end[n, dest] += out_end
                    end
                end
            else
                for (i_a, a) in enumerate(auto_list)
                    rhs_cyc[i_a] = driven_auto_in[a]
                    rhs_cyc_end[i_a] = 0.0
                end
                for a in auto_list
                    k = kernels[a]
                    u0a = u0_f[a]
                    for (di, dest) in enumerate(k.dests)
                        dest > 0 && is_active_auto[dest] || continue
                        p_i = k.p_init[n, di]
                        p_e = k.p_init_end[n, di]
                        out_hist = u0a * max(0.0, p_i - p_e)
                        out_hist_end = u0a * p_e
                        @inbounds for j in 1:(n - 1)
                            out_hist += auto_influx[j, a] * k.p_mid[n - j + 1, di]
                            ej = auto_influx_end[j, a]
                            if ej != 0.0
                                lag = n - j
                                p_il = k.p_init[lag, di]
                                p_el = k.p_init_end[lag, di]
                                out_hist += ej * max(0.0, p_il - p_el)
                                out_hist_end += ej * p_el
                            end
                        end
                        rhs_cyc[auto_pos[dest]] += out_hist
                        rhs_cyc_end[auto_pos[dest]] += out_hist_end
                    end
                end
                x_cyc = lu_cyc \ rhs_cyc
                x_cyc_end = lu_cyc_end === nothing ? rhs_cyc_end : (lu_cyc_end \ rhs_cyc_end)
                for sp in 1:n_sp
                    auto_influx[n, sp] = 0.0
                    auto_influx_end[n, sp] = 0.0
                end
                for (i_a, a) in enumerate(auto_list)
                    auto_influx[n, a] = max(0.0, x_cyc[i_a])
                    auto_influx_end[n, a] = max(0.0, x_cyc_end[i_a])
                end
            end

            # Accumulate exits from converged step-n autonomous influx into non-autonomous species & counters
            copyto!(u_next, nonauto_base)
            fill!(src_inflow, 0.0)
            for a in auto_list
                k = kernels[a]
                u0a = u0_f[a]
                for (di, dest) in enumerate(k.dests)
                    cnts = k.dest_counters[di]
                    add_dest = (dest > 0 && !is_active_auto[dest])
                    (add_dest || !isempty(cnts)) || continue
                    out_ad_init = u0a * k.p_init[n, di]
                    out_ad_end  = u0a * k.p_init_end[n, di]
                    out_ad_mid  = 0.0
                    @inbounds for j in 1:n
                        out_ad_mid += auto_influx[j, a] * k.p_mid[n - j + 1, di]
                        if j < n
                            ej = auto_influx_end[j, a]
                            if ej != 0.0
                                lag = n - j
                                out_ad_init += ej * k.p_init[lag, di]
                                out_ad_end  += ej * k.p_init_end[lag, di]
                            end
                        end
                    end
                    en_a = auto_influx_end[n, a]
                    if en_a != 0.0 && k.p_init0[di] > 0.0
                        out_ad_init += en_a * k.p_init0[di]
                        out_ad_end  += en_a * k.p_init0[di]
                    end
                    out_ad = out_ad_init + out_ad_mid
                    if add_dest
                        u_next[dest] += out_ad
                        # Right-endpoint atoms arrive at exact t_n with zero remaining within-step exposure
                        src_inflow[dest] += max(0.0, out_ad_init - out_ad_end) + out_ad_mid
                    end
                    for (c_sp, dn) in cnts
                        u_next[c_sp] += Float64(dn) * out_ad
                    end
                end
            end

            # Recompute exact active counts and @infectivity effective counts for autonomous species
            copyto!(u_eff_next, u_next)
            for a in auto_list
                k = kernels[a]
                u0a = u0_f[a]
                ua = u0a * k.S_init[n + 1]
                ue = u0a * k.K_init[n + 1]
                @inbounds for j in 1:n
                    inf_j = auto_influx[j, a]
                    if inf_j != 0.0
                        ua += inf_j * k.S_mid[n - j + 1]
                        ue += inf_j * k.K_mid[n - j + 1]
                    end
                    end_j = auto_influx_end[j, a]
                    if end_j != 0.0
                        ua += end_j * k.S_init[n - j + 1]
                        ue += end_j * k.K_init[n - j + 1]
                    end
                end
                u_next[a] = max(0.0, ua)
                u_eff_next[a] = max(0.0, ue)
            end
            for sp in 1:n_sp
                u_next[sp] = max(0.0, u_next[sp])
                u_eff_next[sp] = max(0.0, u_eff_next[sp])
            end

            if pc == 1
                # R24-H5 / R27-H8: Use left-limit state at t_n- (excluding right-endpoint atomic jumps at exact t_n)
                # when averaging donor counts over the preceding open interval (t_{n-1}, t_n).
                u_left = copy(u_next)
                u_eff_left = copy(u_eff_next)
                for a in auto_list
                    k = kernels[a]
                    u0a = u0_f[a]
                    p_end_tot0 = u0a > 0.0 ? sum(@view k.p_init_end[n, :]) : 0.0
                    add_u = u0a * p_end_tot0
                    add_e = u0a > 0.0 ? (u0a * k.K_init_end[n]) : 0.0
                    @inbounds for j in 1:(n - 1)
                        ej = auto_influx_end[j, a]
                        if ej != 0.0
                            lag = n - j
                            add_u += ej * sum(@view k.p_init_end[lag, :])
                            add_e += ej * k.K_init_end[lag]
                        end
                    end
                    if add_u > 0.0
                        u_left[a] += add_u
                        u_eff_left[a] += add_e
                    end
                    en_a = auto_influx_end[n, a]
                    if en_a > 0.0
                        u_left[a] = max(0.0, u_left[a] - en_a * k.S_init[1])
                        u_eff_left[a] = max(0.0, u_eff_left[a] - en_a * k.K_init[1])
                    end
                    for (di, dest) in enumerate(k.dests)
                        out_ad_end = u0a * k.p_init_end[n, di]
                        @inbounds for j in 1:(n - 1)
                            ej = auto_influx_end[j, a]
                            if ej != 0.0
                                out_ad_end += ej * k.p_init_end[n - j, di]
                            end
                        end
                        if en_a > 0.0 && k.p_init0[di] > 0.0
                            out_ad_end += en_a * k.p_init0[di]
                        end
                        out_ad_end > 0.0 || continue
                        if dest > 0 && !is_active_auto[dest]
                            u_left[dest] = max(0.0, u_left[dest] - out_ad_end)
                            u_eff_left[dest] = max(0.0, u_eff_left[dest] - out_ad_end)
                        end
                        for (c_sp, dn) in k.dest_counters[di]
                            u_left[c_sp] = max(0.0, u_left[c_sp] - Float64(dn) * out_ad_end)
                            u_eff_left[c_sp] = max(0.0, u_eff_left[c_sp] - Float64(dn) * out_ad_end)
                        end
                    end
                end
                u_eval_raw = 0.5 .* (u_cur .+ u_left)
                u_eval_eff = 0.5 .* (u_eff .+ u_eff_left)
            end
        end

        u_cur = u_next
        u_eff = u_eff_next
        u_out[n + 1] = copy(u_cur)
    end

    flln = VolterraFLLNSolution(ts, u_out, copy(ad.species_names),
                                driven_flux, auto_influx, auto_influx_end, prob, h)
    return (flln = flln, u0_f = u0_f)
end

"""
    to_volterra_flln(prob::SellkeProblem; dt = 0.05) -> VolterraFLLNSolution

Compile a well-mixed (possibly non-Markovian) `SellkeProblem` directly into its exact
multi-compartment **Kermack–McKendrick renewal Fluid Law of Large Numbers (FLLN)**
without Erlang phase-type approximation (Pang & Pardoux 2022).

Supports arbitrary `Gamma`, `Weibull`, `LogNormal`, `Dirac`, and `Exponential` passage
times, multi-stage chains (SEIR, SEIAR), `@branch` routing, competing risks, and
`@infectivity` age-of-infection kernels.
"""
function to_volterra_flln(prob::SellkeProblem; dt::Real = 0.05)::VolterraFLLNSolution
    st = _extract_volterra_setup(prob, dt)
    return _solve_volterra_flln(prob, st).flln
end

"""
    to_volterra_fclt(prob::SellkeProblem; dt = 0.25, n_paths = 400,
                     seed = 1) -> VolterraFCLTSolution

Compute the Gaussian-driven **Stochastic Volterra Integral Equation (SVIE)** Functional
Central Limit Theorem (FCLT) fluctuation distribution around `to_volterra_flln(prob; dt)`
(Pang & Pardoux 2022; Forien, Pang & Pardoux 2022).

Captures BOTH orthogonal Gaussian fluctuation sources:
1. Poissonian infection-channel Brownian martingale (`Var = ΔC̄_r[n]`).
2. Exact non-Markovian cohort survival covariance `Cov(1{τ > t}, 1{τ > s}) = F̄(t)(1 - F̄(s))`
   via sequential conditional-exit Gaussian thinning (which vanishes identically for `Dirac`
   sojourns and reduces to the linear-noise Gaussian diffusion (van Kampen / Kurtz FCLT) for
   `Exponential` sojourns!).
"""
function to_volterra_fclt(prob::SellkeProblem;
                          dt::Real = 0.25,
                          n_paths::Integer = 400,
                          seed::Integer = 1)::VolterraFCLTSolution
    M = Int(n_paths)
    M >= 4 || throw(ArgumentError("to_volterra_fclt requires n_paths >= 4; got $M."))

    st = _extract_volterra_setup(prob, dt)
    flln_res = _solve_volterra_flln(prob, st)
    flln = flln_res.flln
    u0_f = flln_res.u0_f
    n_steps, h, ts, n_sp = st.n_steps, st.h, st.ts, st.n_sp
    plan = st.plan
    ad = st.ad
    kernels = st.kernels
    auto_list = st.auto_list
    is_active_auto = st.is_active_auto
    n_drx = length(plan.driven_rx_list)

    auto_pos = Dict{Int, Int}(a => idx for (idx, a) in enumerate(auto_list))
    if any(a -> any(dest -> haskey(auto_pos, dest) && auto_pos[dest] <= auto_pos[a],
                    kernels[a].dests), auto_list)
        throw(ArgumentError("`to_volterra_fclt` currently requires an acyclic autonomous compartment graph (DAG); detected an autonomous cycle. Use `to_volterra_flln` for the deterministic limit or `SellkeIndividual`/`SellkeOrderStat` for stochastic paths."))
    end

    # Reconstruct effective infectivity-weighted FLLN trajectory u_eff_bar[n] for exact @infectivity linearization
    u_eff_bar = [copy(flln.u[n]) for n in 1:(n_steps + 1)]
    for a in auto_list
        k = kernels[a]
        k.has_inf_kernel || continue
        u0a = u0_f[a]
        u_eff_bar[1][a] = u0a * k.K_init[1]
        for n in 1:n_steps
            ue = u0a * k.K_init[n + 1]
            @inbounds for j in 1:n
                inf_j = flln.auto_influx[j, a]
                if inf_j != 0.0
                    ue += inf_j * k.K_mid[n - j + 1]
                end
                end_j = flln.auto_influx_end[j, a]
                if end_j != 0.0
                    ue += end_j * k.K_init[n - j + 1]
                end
            end
            u_eff_bar[n + 1][a] = max(0.0, ue)
        end
    end

    # Precompute linearized Jacobians of driven reaction propensities along the FLLN trajectory:
    # prop_r(u_raw, u_eff) = u_raw[src_sp] * h_r(u_raw, u_eff, t)
    # Keeping u_raw in denominators and u_eff in @infectivity donor numerators matches SellkeHybrid!
    has_wd = any(!=(0), plan.het_rx_mode)
    J_raw = zeros(Float64, n_steps, n_drx, n_sp)
    J_eff = has_wd ? zeros(Float64, n_steps, n_drx, n_sp) : zeros(Float64, 0, 0, 0)
    h_tot_step = zeros(Float64, n_steps, n_sp)
    h_base = zeros(Float64, n_drx)
    h_pert = zeros(Float64, n_drx)
    h_alt_fclt = has_wd ? zeros(Float64, n_drx) : Float64[]
    rx_src = Vector{Int}(undef, n_drx)
    for g in eachindex(plan.groups)
        for pos in plan.grp_rx_pos[g]
            rx_src[pos] = plan.groups[g].src_sp
        end
    end

    for n in 1:n_steps
        n_drx == 0 && break
        t_mid = ts[n] + 0.5 * h
        u_raw_bar = flln.u[n]
        u_eff_b = u_eff_bar[n]
        if has_wd
            _eval_driven_hazards_het!(h_base, h_alt_fclt, plan.driven_h_eval,
                                      plan.driven_het_base_eval, plan.het_rx_mode,
                                      u_raw_bar, u_eff_b, t_mid)
        else
            plan.driven_h_eval(h_base, u_raw_bar, t_mid)
        end
        for pos in 1:n_drx
            h_tot_step[n, rx_src[pos]] += max(0.0, h_base[pos]) * h
        end
        for k in 1:n_sp
            δ_r = max(1e-5, 1e-4 * max(1.0, u_raw_bar[k]))
            u_rp = copy(u_raw_bar)
            u_rp[k] += δ_r
            if has_wd
                _eval_driven_hazards_het!(h_pert, h_alt_fclt, plan.driven_h_eval,
                                          plan.driven_het_base_eval, plan.het_rx_mode,
                                          u_rp, u_eff_b, t_mid)
            else
                plan.driven_h_eval(h_pert, u_rp, t_mid)
            end
            for pos in 1:n_drx
                sp_s = rx_src[pos]
                h0 = max(0.0, h_base[pos])
                h1 = max(0.0, h_pert[pos])
                dh = (h1 == h0) ? 0.0 : ((h1 - h0) / δ_r)
                J_raw[n, pos, k] = (k == sp_s ? h0 : 0.0) + (dh == 0.0 ? 0.0 : u_raw_bar[sp_s] * dh)
            end
            if has_wd
                δ_e = max(1e-5, 1e-4 * max(1.0, u_eff_b[k]))
                u_ep = copy(u_eff_b)
                u_ep[k] += δ_e
                _eval_driven_hazards_het!(h_pert, h_alt_fclt, plan.driven_h_eval,
                                          plan.driven_het_base_eval, plan.het_rx_mode,
                                          u_raw_bar, u_ep, t_mid)
                for pos in 1:n_drx
                    sp_s = rx_src[pos]
                    h0 = max(0.0, h_base[pos])
                    h1 = max(0.0, h_pert[pos])
                    dh_e = (h1 == h0) ? 0.0 : ((h1 - h0) / δ_e)
                    J_eff[n, pos, k] = dh_e == 0.0 ? 0.0 : u_raw_bar[sp_s] * dh_e
                end
            end
        end
    end

    # Precompute conditional exit hazard probabilities q_cond for exact cohort sojourn noise:
    # For a cohort of mean size m, sequential conditional exit fraction at step d given survival
    # to d-1 is q_d = p_d / S_{d-1}, with exact step variance m * S_{d-1} * q_d * (1 - q_d)
    # yielding exact marginal covariance m * S(t) * (1 - S(s)) for all t >= s!
    # For multi-destination (@branch/competing), split total exit variance + multinomial routing variance.
    q_init_tot = Dict{Int, Vector{Float64}}()
    q_mid_tot  = Dict{Int, Vector{Float64}}()
    s_init_prev = Dict{Int, Vector{Float64}}()
    s_mid_prev  = Dict{Int, Vector{Float64}}()
    dest_share_init = Dict{Int, Matrix{Float64}}()
    dest_share_mid  = Dict{Int, Matrix{Float64}}()

    for a in auto_list
        k = kernels[a]
        nd = length(k.dests)
        qi = zeros(Float64, n_steps); qm = zeros(Float64, n_steps)
        si = zeros(Float64, n_steps); sm = zeros(Float64, n_steps)
        dsi = zeros(Float64, n_steps, nd); dsm = zeros(Float64, n_steps, nd)
        for d in 1:n_steps
            sp_i = k.S_init[d]
            pt_i = sum(@view k.p_init[d, :])
            si[d] = sp_i
            qi[d] = sp_i > 0.0 ? clamp(pt_i / sp_i, 0.0, 1.0) : 0.0
            if pt_i > 0.0
                for di in 1:nd
                    dsi[d, di] = k.p_init[d, di] / pt_i
                end
            end

            sp_m = d == 1 ? 1.0 : k.S_mid[d - 1]
            pt_m = sum(@view k.p_mid[d, :])
            sm[d] = sp_m
            qm[d] = sp_m > 0.0 ? clamp(pt_m / sp_m, 0.0, 1.0) : 0.0
            if pt_m > 0.0
                for di in 1:nd
                    dsm[d, di] = k.p_mid[d, di] / pt_m
                end
            end
        end
        q_init_tot[a] = qi; q_mid_tot[a] = qm
        s_init_prev[a] = si; s_mid_prev[a] = sm
        dest_share_init[a] = dsi; dest_share_mid[a] = dsm
    end

    paths = Array{Float64, 3}(undef, n_steps + 1, n_sp, M)
    rng = Random.Xoshiro((seed % UInt64) ⊻ 0x2545f4914f6cdd1d)

    # Helper to draw exact zero-sum centered multinomial Gaussian routing noise for a single cohort
    @inline function _add_cohort_multinomial_noise!(tot_out::Vector{Float64}, nd::Int,
                                                    bar_ex::Float64, p_row, rng_local)
        bar_ex > 0.0 || return nothing
        rem_p = 1.0
        rem_δ = 0.0
        @inbounds for di in 1:(nd - 1)
            pi_d = Float64(p_row[di])
            p_cond = rem_p > 1e-14 ? clamp(pi_d / rem_p, 0.0, 1.0) : 0.0
            v_r = bar_ex * rem_p * p_cond * (1.0 - p_cond)
            z_r = p_cond * rem_δ + (v_r > 0.0 ? sqrt(v_r) * randn(rng_local) : 0.0)
            tot_out[di] += z_r
            rem_δ -= z_r
            rem_p = max(0.0, rem_p - pi_d)
        end
        @inbounds tot_out[nd] += rem_δ
        return nothing
    end

    # Precompute per-step diagonal self-drain rates r_diag[n, sp] and driven exit groupings
    # so stiff driven exits (r_diag * h > 1) use exact exponential-Euler damping + Binomial/Multinomial noise!
    r_diag_max = zeros(Float64, n_steps, n_sp)
    r_diag_scaled = zeros(Float64, n_steps, n_sp)
    x_diag_mat = zeros(Float64, n_steps, n_sp)
    drx_by_src = [Int[] for _ in 1:n_sp]
    for pos in 1:n_drx
        sp_s = rx_src[pos]
        push!(drx_by_src[sp_s], pos)
        for n in 1:n_steps
            rj = max(0.0, J_raw[n, pos, sp_s])
            rj > r_diag_max[n, sp_s] && (r_diag_max[n, sp_s] = rj)
        end
    end
    for sp_s in 1:n_sp
        plist = drx_by_src[sp_s]
        isempty(plist) && continue
        for n in 1:n_steps
            rm = r_diag_max[n, sp_s]
            if rm > 0.0
                rs = 0.0
                if isinf(rm)
                    for pos in plist
                        isinf(J_raw[n, pos, sp_s]) && J_raw[n, pos, sp_s] > 0.0 && (rs += 1.0)
                    end
                    r_diag_scaled[n, sp_s] = rs
                    x_diag_mat[n, sp_s] = Inf
                else
                    for pos in plist
                        rs += max(0.0, J_raw[n, pos, sp_s]) / rm
                    end
                    r_diag_scaled[n, sp_s] = rs
                    x_diag_mat[n, sp_s] = (rm * h) * rs
                end
            end
        end
    end

    # Simulate M independent exact linearized SVIE Gaussian fluctuation paths
    for m_idx in 1:M
        δu = zeros(Float64, n_sp)
        δu_eff = zeros(Float64, n_sp)
        # Per-cohort residual survival perturbation δS_cohort[j] for initial (j=0), midpoint (coh), and endpoint (end)
        δS_init = Dict{Int, Float64}(a => 0.0 for a in auto_list)
        δS_coh  = Dict{Int, Vector{Float64}}(a => zeros(Float64, n_steps) for a in auto_list)
        δS_end  = Dict{Int, Vector{Float64}}(a => zeros(Float64, n_steps) for a in auto_list)

        # Propagate exact t = 0+ zero-atom survival and multinomial routing perturbations across the DAG
        δ_u0 = zeros(Float64, n_sp)
        for a in auto_list
            k = kernels[a]
            nd = length(k.dests)
            s0 = k.S_init[1]
            q0 = clamp(1.0 - s0, 0.0, 1.0)
            if q0 > 0.0 || δ_u0[a] != 0.0
                var0 = u0_f[a] * s0 * q0
                δ_ex0 = q0 * δ_u0[a] + (var0 > 0.0 ? sqrt(var0) * randn(rng) : 0.0)
                δS_init[a] = δ_u0[a] - δ_ex0
                δu[a] = δS_init[a]
                δu_eff[a] = k.has_inf_kernel ? (s0 > 0.0 ? δS_init[a] * (k.K_init[1] / s0) : 0.0) : δS_init[a]
                tot_δ0 = zeros(Float64, nd)
                p0_sum = sum(k.p_init0)
                if nd == 1
                    tot_δ0[1] = δ_ex0
                elseif p0_sum > 0.0
                    share0 = k.p_init0 ./ p0_sum
                    for di in 1:nd
                        tot_δ0[di] = share0[di] * δ_ex0
                    end
                    _add_cohort_multinomial_noise!(tot_δ0, nd, u0_f[a] * p0_sum, share0, rng)
                end
                for (di, dest) in enumerate(k.dests)
                    d0 = tot_δ0[di]
                    if dest > 0
                        if is_active_auto[dest]
                            δ_u0[dest] += d0
                        else
                            δu[dest] += d0
                            δu_eff[dest] += d0
                        end
                    end
                    for (c_sp, dn) in k.dest_counters[di]
                        δu[c_sp] += Float64(dn) * d0
                        δu_eff[c_sp] += Float64(dn) * d0
                    end
                end
            end
        end

        for sp in 1:n_sp
            paths[1, sp, m_idx] = flln.u[1][sp] + δu[sp]
        end

        for n in 1:n_steps
            # 1. Exponential-Euler stabilized linearized driven flux perturbation + exact Binomial/Multinomial noise
            δ_rx = zeros(Float64, n_drx)
            for pos in 1:n_drx
                sp_s = rx_src[pos]
                x_diag = x_diag_mat[n, sp_s]
                rm = r_diag_max[n, sp_s]
                rs = r_diag_scaled[n, sp_s]
                if isinf(rm) && rs > 0.0
                    # Instantaneous drain limit: infinite-rate channels drain δu[sp_s] proportionally
                    δ_rx[pos] = (isinf(J_raw[n, pos, sp_s]) && J_raw[n, pos, sp_s] > 0.0) ? (δu[sp_s] / rs) : 0.0
                elseif x_diag > 1e-8 && rm > 0.0 && rs > 0.0
                    # Exact overflow-free form: (-expm1(-x_diag) / (rm * rs * h)) * (J * h * δu)
                    # simplifies with `h` cancelling identically and `J / rm` O(1)!
                    lin_scaled = 0.0
                    if has_wd
                        @inbounds for k in 1:n_sp
                            du_k = δu[k]
                            du_k != 0.0 && (lin_scaled += (J_raw[n, pos, k] / rm) * du_k)
                            due_k = δu_eff[k]
                            due_k != 0.0 && (lin_scaled += (J_eff[n, pos, k] / rm) * due_k)
                        end
                    else
                        @inbounds for k in 1:n_sp
                            du_k = δu[k]
                            du_k != 0.0 && (lin_scaled += (J_raw[n, pos, k] / rm) * du_k)
                        end
                    end
                    δ_rx[pos] = (-expm1(-x_diag) / rs) * lin_scaled
                else
                    lin_h = 0.0
                    if has_wd
                        @inbounds for k in 1:n_sp
                            du_k = δu[k]
                            du_k != 0.0 && (lin_h += (J_raw[n, pos, k] * h) * du_k)
                            due_k = δu_eff[k]
                            due_k != 0.0 && (lin_h += (J_eff[n, pos, k] * h) * due_k)
                        end
                    else
                        @inbounds for k in 1:n_sp
                            du_k = δu[k]
                            du_k != 0.0 && (lin_h += (J_raw[n, pos, k] * h) * du_k)
                        end
                    end
                    phi1 = 1.0 - 0.5 * x_diag + (x_diag * x_diag) / 6.0
                    δ_rx[pos] = phi1 * lin_h
                end
            end
            for sp_s in 1:n_sp
                plist = drx_by_src[sp_s]
                isempty(plist) && continue
                exp_neg_x = exp(-h_tot_step[n, sp_s])
                if length(plist) == 1
                    pos = plist[1]
                    bar_flux = max(0.0, flln.driven_flux[n, pos])
                    if bar_flux > 0.0
                        δ_rx[pos] += sqrt(bar_flux * exp_neg_x) * randn(rng)
                    end
                else
                    bar_tot = 0.0
                    for pos in plist
                        bar_tot += max(0.0, flln.driven_flux[n, pos])
                    end
                    bar_tot > 0.0 || continue
                    np = length(plist)
                    shares = Float64[max(0.0, flln.driven_flux[n, pos]) / bar_tot for pos in plist]
                    z_tot = sqrt(bar_tot * exp_neg_x) * randn(rng)
                    noise_vec = Float64[shares[j] * z_tot for j in 1:np]
                    _add_cohort_multinomial_noise!(noise_vec, np, bar_tot, shares, rng)
                    for j in 1:np
                        δ_rx[plist[j]] += noise_vec[j]
                    end
                end
            end

            δu_next = copy(δu)
            for pos in 1:n_drx
                df = δ_rx[pos]
                rx = ad.reactions[plan.driven_rx_list[pos]]
                for (sp, c) in rx.net
                    if is_active_auto[sp]
                        if c > 0
                            δS_coh[sp][n] += c * df
                        end
                    else
                        δu_next[sp] += c * df
                    end
                end
            end

            # 2. Exact non-Markovian cohort survival & per-cohort multinomial routing fluctuations
            for a in auto_list
                k = kernels[a]
                nd = length(k.dests)
                qi = q_init_tot[a][n]
                si = s_init_prev[a][n]
                # Initial cohort exit perturbation at step n
                var_i = u0_f[a] * si * qi * (1.0 - qi)
                δ_ex_i = qi * δS_init[a] + (var_i > 0.0 ? sqrt(var_i) * randn(rng) : 0.0)
                δS_init[a] -= δ_ex_i

                tot_δ_out_int = zeros(Float64, nd)
                tot_δ_out_end = zeros(Float64, nd)
                tmp_δ = zeros(Float64, nd)
                if nd == 1
                    tmp_δ[1] = δ_ex_i
                elseif nd > 1
                    dsi_row = @view dest_share_init[a][n, :]
                    for di in 1:nd
                        tmp_δ[di] = dsi_row[di] * δ_ex_i
                    end
                    bar_ex_i = u0_f[a] * sum(@view k.p_init[n, :])
                    _add_cohort_multinomial_noise!(tmp_δ, nd, bar_ex_i, dsi_row, rng)
                end
                for di in 1:nd
                    pi_d = k.p_init[n, di]
                    pe_d = k.p_init_end[n, di]
                    ef = pi_d > 0.0 ? clamp(pe_d / pi_d, 0.0, 1.0) : 0.0
                    bar_d = u0_f[a] * pi_d
                    z_split = (0.0 < ef < 1.0 && bar_d > 0.0) ? sqrt(bar_d * ef * (1.0 - ef)) * randn(rng) : 0.0
                    tot_δ_out_end[di] += ef * tmp_δ[di] + z_split
                    tot_δ_out_int[di] += (1.0 - ef) * tmp_δ[di] - z_split
                end

                # Entering midpoint cohorts j = 1..n at lag d = n - j + 1
                coh_a = δS_coh[a]
                qm_vec = q_mid_tot[a]
                sm_vec = s_mid_prev[a]
                dsm_mat = dest_share_mid[a]
                @inbounds for j in 1:n
                    d = n - j + 1
                    qm = qm_vec[d]
                    sm = sm_vec[d]
                    bar_in = max(0.0, flln.auto_influx[j, a])
                    var_m = bar_in * sm * qm * (1.0 - qm)
                    δ_ex_m = qm * coh_a[j] + (var_m > 0.0 ? sqrt(var_m) * randn(rng) : 0.0)
                    coh_a[j] -= δ_ex_m
                    if nd == 1
                        tot_δ_out_int[1] += δ_ex_m
                    elseif nd > 1
                        dsm_row = @view dsm_mat[d, :]
                        for di in 1:nd
                            tot_δ_out_int[di] += dsm_row[di] * δ_ex_m
                        end
                        bar_ex_m = bar_in * sum(@view k.p_mid[d, :])
                        _add_cohort_multinomial_noise!(tot_δ_out_int, nd, bar_ex_m, dsm_row, rng)
                    end
                end

                # Entering right-endpoint atomic cohorts j = 1..n-1 at grid-aligned lag = n - j
                end_a = δS_end[a]
                qi_vec = q_init_tot[a]
                si_vec = s_init_prev[a]
                dsi_mat = dest_share_init[a]
                @inbounds for j in 1:(n - 1)
                    lag = n - j
                    ql = qi_vec[lag]
                    sl = si_vec[lag]
                    bar_en = max(0.0, flln.auto_influx_end[j, a])
                    (bar_en == 0.0 && end_a[j] == 0.0) && continue
                    var_e = bar_en * sl * ql * (1.0 - ql)
                    δ_ex_e = ql * end_a[j] + (var_e > 0.0 ? sqrt(var_e) * randn(rng) : 0.0)
                    end_a[j] -= δ_ex_e
                    fill!(tmp_δ, 0.0)
                    if nd == 1
                        tmp_δ[1] = δ_ex_e
                    elseif nd > 1
                        dsi_row = @view dsi_mat[lag, :]
                        for di in 1:nd
                            tmp_δ[di] = dsi_row[di] * δ_ex_e
                        end
                        bar_ex_e = bar_en * sum(@view k.p_init[lag, :])
                        _add_cohort_multinomial_noise!(tmp_δ, nd, bar_ex_e, dsi_row, rng)
                    end
                    for di in 1:nd
                        pi_d = k.p_init[lag, di]
                        pe_d = k.p_init_end[lag, di]
                        ef = pi_d > 0.0 ? clamp(pe_d / pi_d, 0.0, 1.0) : 0.0
                        bar_d = bar_en * pi_d
                        z_split = (0.0 < ef < 1.0 && bar_d > 0.0) ? sqrt(bar_d * ef * (1.0 - ef)) * randn(rng) : 0.0
                        tot_δ_out_end[di] += ef * tmp_δ[di] + z_split
                        tot_δ_out_int[di] += (1.0 - ef) * tmp_δ[di] - z_split
                    end
                end
                # Instant zero-atom exit for right-endpoint arrivals at exact t_n
                s0_a = k.S_init[1]
                q0_a = clamp(1.0 - s0_a, 0.0, 1.0)
                bar_en_n = max(0.0, flln.auto_influx_end[n, a])
                if q0_a > 0.0 && (bar_en_n > 0.0 || end_a[n] != 0.0)
                    var0_e = bar_en_n * s0_a * q0_a
                    δ_ex0_e = q0_a * end_a[n] + (var0_e > 0.0 ? sqrt(var0_e) * randn(rng) : 0.0)
                    end_a[n] -= δ_ex0_e
                    p0_sum = sum(k.p_init0)
                    if nd == 1
                        tot_δ_out_end[1] += δ_ex0_e
                    elseif p0_sum > 0.0
                        share0 = k.p_init0 ./ p0_sum
                        for di in 1:nd
                            tot_δ_out_end[di] += share0[di] * δ_ex0_e
                        end
                        _add_cohort_multinomial_noise!(tot_δ_out_end, nd, bar_en_n * p0_sum, share0, rng)
                    end
                end

                for (di, dest) in enumerate(k.dests)
                    d_int = tot_δ_out_int[di]
                    d_end = tot_δ_out_end[di]
                    d_tot = d_int + d_end
                    if dest > 0
                        if is_active_auto[dest]
                            δS_coh[dest][n] += d_int
                            δS_end[dest][n] += d_end
                        else
                            δu_next[dest] += d_tot
                        end
                    end
                    for (c_sp, dn) in k.dest_counters[di]
                        δu_next[c_sp] += Float64(dn) * d_tot
                    end
                end
            end

            # Total active perturbation and @infectivity effective perturbation for autonomous species a
            δu_eff_next = copy(δu_next)
            for a in auto_list
                k = kernels[a]
                coh_a = δS_coh[a]
                end_a = δS_end[a]
                acc = δS_init[a]
                if k.has_inf_kernel
                    w0 = k.S_init[n + 1] > 0.0 ? (k.K_init[n + 1] / k.S_init[n + 1]) : 0.0
                    acc_eff = w0 * δS_init[a]
                    @inbounds for j in 1:n
                        d = n - j + 1
                        acc += coh_a[j] + end_a[j]
                        wd = k.S_mid[d] > 0.0 ? (k.K_mid[d] / k.S_mid[d]) : 0.0
                        we = k.S_init[d] > 0.0 ? (k.K_init[d] / k.S_init[d]) : 0.0
                        acc_eff += wd * coh_a[j] + we * end_a[j]
                    end
                    δu_next[a] = acc
                    δu_eff_next[a] = acc_eff
                else
                    @inbounds for j in 1:n
                        acc += coh_a[j] + end_a[j]
                    end
                    δu_next[a] = acc
                    δu_eff_next[a] = acc
                end
            end

            δu = δu_next
            δu_eff = δu_eff_next
            @inbounds for sp in 1:n_sp
                paths[n + 1, sp, m_idx] = flln.u[n + 1][sp] + δu[sp]
            end
        end
    end

    mean_d = Dict{Symbol, Vector{Float64}}()
    sd_d   = Dict{Symbol, Vector{Float64}}()
    lo_d   = Dict{Symbol, Vector{Float64}}()
    hi_d   = Dict{Symbol, Vector{Float64}}()
    n_t = n_steps + 1
    for (sp_i, sym) in enumerate(ad.species_names)
        mv = Vector{Float64}(undef, n_t)
        sv = Vector{Float64}(undef, n_t)
        lv = Vector{Float64}(undef, n_t)
        hv = Vector{Float64}(undef, n_t)
        for ti in 1:n_t
            slice = @view paths[ti, sp_i, :]
            m = sum(slice) / M
            s = sqrt(sum((x - m)^2 for x in slice) / (M - 1))
            mv[ti] = m
            sv[ti] = s
            lv[ti] = max(0.0, m - 1.96 * s)
            hv[ti] = m + 1.96 * s
        end
        mean_d[sym] = mv
        sd_d[sym] = sv
        lo_d[sym] = lv
        hi_d[sym] = hv
    end

    return VolterraFCLTSolution(ts, flln, copy(ad.species_names),
                                mean_d, sd_d, lo_d, hi_d, paths, M)
end
