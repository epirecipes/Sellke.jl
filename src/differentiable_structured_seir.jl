# ===========================================================================
# Structured Continuous-Time SEIR, Asymmetric C^1 Causal Shedding &
# Exact Interval-Censored Removal-Time Inference (Sellke.Experimental)
#
# Extends `SellkeSmoothHazardPosterior` to real-world outbreak structure:
#   1. General compactly supported C^1 causal Beta(a, b) shedding kernels
#      (a >= 3, b >= 3), with unit normalized-time integral ∫_0^1 ψ(u) du = 1
#      (physical-time integral D_k) and ψ(0) = ψ(1) = ψ'(0) = ψ'(1) = 0,
#      returning both CDF Ψ(u) and survival S(u) = 1 - Ψ(u) to avoid upper-tail
#      cancellation.
#   2. Explicit pre-infectious latent durations E_k >= 0 (SEIR staging):
#      infection at T_k = R_k - D_k - E_k, infectiousness onset at
#      O_k = R_k - D_k, removal at R_k, shedding strictly on (O_k, R_k).
#   3. Two-level structured mixing across G groups (households/compounds +
#      community): group-specific hazards
#      h_g(t) = λ_ext + ∑_k (β_C / N + 1_{g_k == g} β_H / N_g) ψ((t - O_k)/D_k)
#      with exact group-wise analytic escapee marginalization and
#      falling-factorial multiplicity ∏_g S_{0,g}! / (S_{0,g} - n_{sec,g})!.
#   4. Exact interval-censored continuous removal times R_k ∈ (R_lo, R_hi]
#      for unordered identical or disjoint bins within each group, via smooth
#      sigmoid parameterization with exact change-of-variables Jacobian and
#      within-group identical-bin symmetry factor 1 / ∏_{g,b} m_{g,b}!.
# ===========================================================================

using SpecialFunctions: beta_inc

# ---------------------------------------------------------------------------
# 1. General C^1 Compactly Supported Beta(a, b) Causal Shedding Kernel
# ---------------------------------------------------------------------------

"""
    _beta_ab_kernel(u::Float64, a::Float64, b::Float64, inv_B::Float64)

Evaluate the compactly supported C^1 causal Beta(a, b) shedding kernel
(`a >= 3`, `b >= 3`) at normalized infectious-period fraction `u = (t - O_k) / D_k`:
- `ψ(u)  = u^(a-1) (1 - u)^(b-1) / B(a, b)` for `0 < u < 1`, `0` otherwise,
- `dψ(u) = u^(a-2) (1 - u)^(b-2) ((a - 1)(1 - u) - (b - 1)u) / B(a, b)`,
- `Ψ(u)  = ∫_0^u ψ(v) dv = I_u(a, b)`, `S(u) = 1 - Ψ(u)`.

Uses a zero-allocation exact polynomial fast path when `a == 3.0 && b == 3.0`,
computing `S(u) = Ψ(1 - u)` by symmetry to prevent upper-tail cancellation.
"""
@inline function _beta_ab_kernel(u::Float64, a::Float64, b::Float64, inv_B::Float64)
    if u <= 0.0
        return (ψ = 0.0, dψ = 0.0, Ψ = 0.0, S = 1.0)
    elseif u >= 1.0
        return (ψ = 0.0, dψ = 0.0, Ψ = 1.0, S = 0.0)
    elseif a == 3.0 && b == 3.0
        om = 1.0 - u
        u2 = u * u
        om2 = om * om
        ψ = 30.0 * u2 * om2
        dψ = 60.0 * u * om * (1.0 - 2.0 * u)
        Ψ = clamp(u2 * u * (10.0 - 15.0 * u + 6.0 * u2), 0.0, 1.0)
        S = clamp(om2 * om * (10.0 - 15.0 * om + 6.0 * om2), 0.0, 1.0)
        return (ψ = ψ, dψ = dψ, Ψ = Ψ, S = S)
    else
        om = 1.0 - u
        ua2 = u^(a - 2.0)
        ob2 = om^(b - 2.0)
        base = ua2 * ob2 * inv_B
        ψ = base * u * om
        dψ = base * ((a - 1.0) * om - (b - 1.0) * u)
        Ψ, S = beta_inc(a, b, u)
        return (ψ = ψ, dψ = dψ, Ψ = Ψ, S = S)
    end
end

@inline function _beta_ab_cdf_diff(u_hi::Float64, kr_hi, u_lo::Float64, kr_lo)::Float64
    if u_lo >= 0.5 && u_hi >= 0.5
        return max(0.0, kr_lo.S - kr_hi.S)
    else
        return max(0.0, kr_hi.Ψ - kr_lo.Ψ)
    end
end

# ---------------------------------------------------------------------------
# 2. Structured SEIR & Interval-Censored Removal-Time Outbreak Data
# ---------------------------------------------------------------------------

"""
    StructuredSEIROutbreak(S0_by_group, removal_times, case_groups;
                           founder_indices = [1],
                           founder_infection_times = nothing,
                           founder_onset_times = nothing,
                           removal_intervals = nothing,
                           t0 = 0.0, T_end = nothing)

Structured multi-group (e.g., household/compound + community) continuous-time
outbreak record for smooth causal SEIR/SIR inference.

Observation convention for interval-censored secondary removals (`removal_lo < removal_hi`):
- Within each group `g`, secondary intervals must be pairwise **identical or disjoint**
  (unordered identical-bin count semantics, discarding within-bin order via `1 / m_{g,b}!`).
- Partially overlapping nonidentical secondary intervals within the same group are rejected.
- `founder_indices` preserves caller order (duplicates rejected) so metadata vectors
  `founder_infection_times` and `founder_onset_times` stay aligned with their founders.
"""
struct StructuredSEIROutbreak
    S0_by_group::Vector{Int}
    I0_by_group::Vector{Int}
    N_by_group::Vector{Int}
    N_total::Int
    removal_times::Vector{Float64}
    removal_lo::Vector{Float64}
    removal_hi::Vector{Float64}
    case_groups::Vector{Int}
    founder_indices::Vector{Int}
    founder_infection_times::Union{Nothing, Vector{Float64}}
    founder_onset_times::Union{Nothing, Vector{Float64}}
    t0::Float64
    T_end::Float64
    function StructuredSEIROutbreak(
        S0_by_group::AbstractVector{<:Integer},
        removal_times::AbstractVector{<:Real},
        case_groups::AbstractVector{<:Integer};
        founder_indices::AbstractVector{<:Integer} = Int[1],
        founder_infection_times::Union{Nothing, AbstractVector{<:Real}} = nothing,
        founder_onset_times::Union{Nothing, AbstractVector{<:Real}} = nothing,
        removal_intervals::Union{Nothing, AbstractVector{<:Tuple{Real, Real}}} = nothing,
        t0::Real = 0.0,
        T_end::Union{Nothing, Real} = nothing,
    )
        S0g = Int.(S0_by_group)
        G = length(S0g)
        G >= 1 || throw(ArgumentError("Need at least 1 group in S0_by_group."))
        all(s -> s >= 0, S0g) || throw(ArgumentError("S0_by_group entries must be >= 0."))

        Rs = Float64.(removal_times)
        n = length(Rs)
        n >= 1 || throw(ArgumentError("Need at least 1 observed case in removal_times."))
        all(isfinite, Rs) || throw(ArgumentError("removal_times must be finite."))

        cg = Int.(case_groups)
        length(cg) == n || throw(ArgumentError("case_groups length must match removal_times."))
        all(g -> 1 <= g <= G, cg) || throw(ArgumentError("case_groups entries must be in 1:$G."))

        fidx = Int.(founder_indices)
        !isempty(fidx) || throw(ArgumentError("Need at least 1 founder index."))
        allunique(fidx) || throw(ArgumentError("founder_indices must not contain duplicates."))
        all(k -> 1 <= k <= n, fidx) || throw(ArgumentError("founder_indices out of bounds 1:$n."))
        fset = Set(fidx)

        I0g = zeros(Int, G)
        nsec_g = zeros(Int, G)
        for k in 1:n
            if k in fset
                I0g[cg[k]] += 1
            else
                nsec_g[cg[k]] += 1
            end
        end
        for g in 1:G
            nsec_g[g] <= S0g[g] ||
                throw(ArgumentError("Group $g has $(nsec_g[g]) secondary cases > S0_g=$(S0g[g])."))
        end
        Ng = S0g .+ I0g
        Ntot = sum(Ng)
        Ntot >= 1 || throw(ArgumentError("Total population N must be >= 1."))

        Rlo = copy(Rs)
        Rhi = copy(Rs)
        if removal_intervals !== nothing
            length(removal_intervals) == n ||
                throw(ArgumentError("removal_intervals length must match removal_times."))
            for k in 1:n
                lo = Float64(removal_intervals[k][1])
                hi = Float64(removal_intervals[k][2])
                (isfinite(lo) && isfinite(hi) && lo <= hi) ||
                    throw(ArgumentError("Invalid removal interval ($lo, $hi) for case $k."))
                Rlo[k] = lo
                Rhi[k] = hi
                Rs[k] = lo < hi ? (0.5 * (lo + hi)) : lo
            end
            # Enforce identical-or-disjoint secondary intervals within each group (M1)
            for g in 1:G
                sec_iv = [(Rlo[k], Rhi[k]) for k in 1:n if !(k in fset) && cg[k] == g && Rlo[k] < Rhi[k]]
                for a in 1:length(sec_iv), b in (a + 1):length(sec_iv)
                    la, ha = sec_iv[a]; lb, hb = sec_iv[b]
                    identical = (la == lb && ha == hb)
                    disjoint = (ha <= lb || hb <= la)
                    (identical || disjoint) ||
                        throw(ArgumentError("Partially overlapping nonidentical secondary removal intervals ($la,$ha) and ($lb,$hb) in group $g are unsupported; supply identical or disjoint bins."))
                end
            end
        end

        f_inf = if founder_infection_times === nothing
            nothing
        else
            ft = Float64.(founder_infection_times)
            length(ft) == length(fidx) ||
                throw(ArgumentError("founder_infection_times length must match founder_indices."))
            all(isfinite, ft) || throw(ArgumentError("founder_infection_times must be finite."))
            for (ii, k) in enumerate(fidx)
                ft[ii] < Rhi[k] ||
                    throw(ArgumentError("Founder $k infection time $(ft[ii]) must be < removal upper bound $(Rhi[k])."))
            end
            ft
        end

        f_ons = if founder_onset_times === nothing
            nothing
        else
            fo = Float64.(founder_onset_times)
            length(fo) == length(fidx) ||
                throw(ArgumentError("founder_onset_times length must match founder_indices."))
            all(isfinite, fo) || throw(ArgumentError("founder_onset_times must be finite."))
            for (ii, k) in enumerate(fidx)
                fo[ii] < Rhi[k] ||
                    throw(ArgumentError("Founder $k onset time $(fo[ii]) must be < removal upper bound $(Rhi[k])."))
                if f_inf !== nothing
                    fo[ii] >= f_inf[ii] ||
                        throw(ArgumentError("Founder $k onset time $(fo[ii]) must be >= infection time $(f_inf[ii])."))
                end
            end
            fo
        end

        t0f = Float64(t0)
        Tef = T_end === nothing ? maximum(Rhi) : Float64(T_end)
        (isfinite(t0f) && isfinite(Tef) && Tef > t0f) ||
            throw(ArgumentError("Require finite t0 < T_end."))

        return new(S0g, I0g, Ng, Ntot, Rs, Rlo, Rhi, cg, fidx, f_inf, f_ons, t0f, Tef)
    end
end

"""
    simulate_structured_seir_outbreak(S0_by_group, founder_groups, β_comm, β_house,
                                      inf_family, inf_scale, inf_shape;
                                      latent_family = :none,
                                      latent_scale = 1.0,
                                      latent_shape = 3.0,
                                      shed_a = 3.0, shed_b = 3.0,
                                      λ_ext = 0.0, t0 = 0.0, T_end = 40.0,
                                      founder_onset_times = nothing,
                                      bin_width = 0.0, seed = 1)

Exact Sellke forward simulator for the two-level structured (household/compound +
community) SEIR/SIR model with compactly supported `Beta(shed_a, shed_b)` causal
shedding (`shed_a >= 3`, `shed_b >= 3`). When `bin_width > 0`, assigns each removal
`r` to the right-closed bin `((ceil(r/bw)-1)*bw, ceil(r/bw)*bw]` (`lo < r <= hi`).
"""
function simulate_structured_seir_outbreak(
    S0_by_group::AbstractVector{<:Integer},
    founder_groups::AbstractVector{<:Integer},
    β_comm::Real,
    β_house::Real,
    inf_family::Symbol,
    inf_scale::Real,
    inf_shape::Real;
    latent_family::Symbol = :none,
    latent_scale::Real = 1.0,
    latent_shape::Real = 3.0,
    shed_a::Real = 3.0,
    shed_b::Real = 3.0,
    λ_ext::Real = 0.0,
    t0::Real = 0.0,
    T_end::Real = 40.0,
    founder_onset_times::Union{Nothing, AbstractVector{<:Real}} = nothing,
    bin_width::Real = 0.0,
    seed::Integer = 1,
)
    S0g = Int.(S0_by_group)
    G = length(S0g)
    (G >= 1 && all(s -> s >= 0, S0g)) ||
        throw(ArgumentError("S0_by_group must be non-empty with entries >= 0."))
    fg = Int.(founder_groups)
    I0 = length(fg)
    I0 >= 1 || throw(ArgumentError("Need at least 1 founder in founder_groups."))
    all(g -> 1 <= g <= G, fg) || throw(ArgumentError("founder_groups must be in 1:$G."))
    if founder_onset_times !== nothing
        length(founder_onset_times) == I0 ||
            throw(ArgumentError("founder_onset_times length must match founder_groups."))
        all(isfinite, founder_onset_times) ||
            throw(ArgumentError("founder_onset_times must be finite."))
    end
    βC = Float64(β_comm); βH = Float64(β_house); lext = Float64(λ_ext)
    (isfinite(βC) && βC >= 0.0 && isfinite(βH) && βH >= 0.0 &&
     isfinite(lext) && lext >= 0.0 && (βC > 0.0 || βH > 0.0 || lext > 0.0)) ||
        throw(ArgumentError("Require finite β_comm >= 0, β_house >= 0, λ_ext >= 0 (not all zero)."))
    inf_family in (:dirac, :exponential, :weibull, :gamma) ||
        throw(ArgumentError("Unsupported inf_family=$inf_family."))
    latent_family in (:none, :dirac, :exponential, :weibull, :gamma) ||
        throw(ArgumentError("Unsupported latent_family=$latent_family."))
    isc = Float64(inf_scale); ish = Float64(inf_shape)
    (isfinite(isc) && isc > 0.0 && isfinite(ish) && ish > 0.0) ||
        throw(ArgumentError("inf_scale and inf_shape must be finite and > 0."))
    lsc = Float64(latent_scale); lsh = Float64(latent_shape)
    if latent_family !== :none
        (isfinite(lsc) && lsc > 0.0 && isfinite(lsh) && lsh > 0.0) ||
            throw(ArgumentError("latent_scale and latent_shape must be finite and > 0."))
    end
    sa = Float64(shed_a); sb = Float64(shed_b)
    (isfinite(sa) && isfinite(sb) && sa >= 3.0 && sb >= 3.0) ||
        throw(ArgumentError("Require finite shed_a >= 3.0 and shed_b >= 3.0 for C^1 shedding."))
    inv_B = exp(-logbeta(sa, sb))
    t0f = Float64(t0); Tef = Float64(T_end); bw = Float64(bin_width)
    (isfinite(t0f) && isfinite(Tef) && Tef > t0f && isfinite(bw) && bw >= 0.0) ||
        throw(ArgumentError("Require finite t0 < T_end and bin_width >= 0."))

    I0g = zeros(Int, G)
    for g in fg
        I0g[g] += 1
    end
    Ng = S0g .+ I0g
    Ntot = sum(Ng)
    inv_N = 1.0 / Float64(Ntot)

    rng = MersenneTwister(Int(seed))
    function _draw_dur(fam::Symbol, sc::Float64, sh::Float64)
        if fam === :none
            return 0.0
        elseif fam === :dirac
            return sc
        elseif fam === :exponential
            return rand(rng, Exponential(sc))
        elseif fam === :weibull
            return rand(rng, Weibull(sh, sc))
        else # :gamma
            return rand(rng, Gamma(sh, sc))
        end
    end

    Q_by_g = [sort!([rand(rng, Exponential(1.0)) for _ in 1:S0g[g]]) for g in 1:G]
    next_q_idx = ones(Int, G)

    inf_times = Float64[]
    ons_times = Float64[]
    rem_times = Float64[]
    inf_durs = Float64[]
    lat_durs = Float64[]
    groups_all = Int[]

    for ii in 1:I0
        d = _draw_dur(inf_family, isc, ish)
        e = _draw_dur(latent_family, lsc, lsh)
        ons = founder_onset_times === nothing ? t0f : Float64(founder_onset_times[ii])
        push!(inf_times, ons - e)
        push!(ons_times, ons)
        push!(rem_times, ons + d)
        push!(inf_durs, d)
        push!(lat_durs, e)
        push!(groups_all, fg[ii])
    end

    function cum_H_group(g::Int, t::Float64)::Float64
        H = lext * (t - t0f)
        αC = βC * inv_N
        αH = Ng[g] > 0 ? (βH / Float64(Ng[g])) : 0.0
        @inbounds for k in eachindex(ons_times)
            dk = inf_durs[k]
            ok = ons_times[k]
            ut = (t - ok) / dk
            u0 = (t0f - ok) / dk
            kr_t = _beta_ab_kernel(ut, sa, sb, inv_B)
            kr_0 = _beta_ab_kernel(u0, sa, sb, inv_B)
            coef = αC + (groups_all[k] == g ? αH : 0.0)
            H += coef * dk * _beta_ab_cdf_diff(ut, kr_t, u0, kr_0)
        end
        return H
    end

    t_cur = t0f
    while true
        best_t = Inf
        best_g = 0
        for g in 1:G
            idx = next_q_idx[g]
            idx > S0g[g] && continue
            q_target = Q_by_g[g][idx]
            H_end = cum_H_group(g, Tef)
            H_end < q_target && continue
            H_cur = cum_H_group(g, t_cur)
            t_hit = if H_cur >= q_target
                t_cur
            else
                lo = t_cur; hi = Tef
                for _ in 1:64
                    mid = 0.5 * (lo + hi)
                    if cum_H_group(g, mid) >= q_target
                        hi = mid
                    else
                        lo = mid
                    end
                end
                0.5 * (lo + hi)
            end
            if t_hit < best_t
                best_t = t_hit
                best_g = g
            end
        end
        best_g == 0 && break
        next_q_idx[best_g] += 1
        e = _draw_dur(latent_family, lsc, lsh)
        d = _draw_dur(inf_family, isc, ish)
        push!(inf_times, best_t)
        push!(ons_times, best_t + e)
        push!(rem_times, best_t + e + d)
        push!(inf_durs, d)
        push!(lat_durs, e)
        push!(groups_all, best_g)
        t_cur = best_t
    end

    f_idx = collect(1:I0)
    sec_idx = collect((I0 + 1):length(rem_times))
    if bw > 0.0
        # Sort secondary cases by bin index (discarding within-bin order)
        sort!(sec_idx; by = k -> (ceil(Int, rem_times[k] / bw), groups_all[k]))
    else
        sort!(sec_idx; by = k -> rem_times[k])
    end
    perm = vcat(f_idx, sec_idx)

    R_ord = rem_times[perm]
    T_ord = inf_times[perm]
    O_ord = ons_times[perm]
    D_ord = inf_durs[perm]
    E_ord = lat_durs[perm]
    g_ord = groups_all[perm]

    intervals = if bw > 0.0
        [(begin
            b = ceil(r / bw)
            ((b - 1.0) * bw, b * bw)
        end) for r in R_ord]
    else
        nothing
    end

    ob = StructuredSEIROutbreak(
        S0g, R_ord, g_ord;
        founder_indices = collect(1:I0),
        founder_infection_times = T_ord[1:I0],
        founder_onset_times = O_ord[1:I0],
        removal_intervals = intervals,
        t0 = t0f, T_end = Tef,
    )
    return (outbreak = ob, infection_times = T_ord, onset_times = O_ord,
            removal_times = R_ord, inf_durations = D_ord, latent_durations = E_ord,
            groups = g_ord)
end

# ---------------------------------------------------------------------------
# 3. Structured SEIR Smooth-Shedding Posterior with Exact Gradients
# ---------------------------------------------------------------------------

"""
    SellkeStructuredSEIRPosterior(outbreak::StructuredSEIROutbreak;
                                  inf_family = :weibull,
                                  latent_family = :none,
                                  shed_a = 3.0, shed_b = 3.0,
                                  two_level_mixing = true,
                                  infer_inf_scale = true,
                                  infer_inf_shape = false,
                                  fixed_inf_scale = 5.0,
                                  fixed_inf_shape = 3.0,
                                  infer_latent_scale = false,
                                  infer_latent_shape = false,
                                  fixed_latent_scale = 1.0,
                                  fixed_latent_shape = 3.0,
                                  λ_ext = 0.0,
                                  prior_log_β_comm = (0.0, 2.0),
                                  prior_log_β_house = (0.0, 2.0),
                                  prior_log_inf_scale = (0.0, 2.0),
                                  prior_log_inf_shape = (log(3.0), 1.0),
                                  prior_log_latent_scale = (0.0, 2.0),
                                  prior_log_latent_shape = (log(3.0), 1.0))

Smooth continuous-time posterior (`C^1` on the interior of the positive-density
causal support) supporting:
- General `Beta(shed_a, shed_b)` (`a >= 3, b >= 3`) causal shedding kernels;
- Explicit pre-infectious latent periods (`latent_family ∈ (:none, :dirac, :exponential, :weibull, :gamma)`);
- Homogeneous (`two_level_mixing = false`) or two-level community + household/compound
  mixing (`two_level_mixing = true`);
- Exact interval-censored removal times via smooth sigmoid change-of-variables
  Jacobian `log(w) + log σ(η) + log(1 - σ(η))` (integrating the likelihood over
  the observation interval) and identical-bin symmetry factor `1 / ∏_{g,b} m_{g,b}!`.

Founder-time conventions:
- When `founder_onset_times` (and `founder_infection_times` for SEIR) are known,
  the likelihood is a normalized joint marked-process density over secondary
  infections in `(t0, T_end]` followed to removal.
- When founder times are omitted (`nothing`), founder durations are sampled under
  an improper flat founder-time convention (conditioning on observed founder
  removals; not a normalized joint density over founder removal times).
"""
struct SellkeStructuredSEIRPosterior <: AbstractSellkePosterior
    outbreak::StructuredSEIROutbreak
    inf_family::Symbol
    latent_family::Symbol
    shed_a::Float64
    shed_b::Float64
    inv_B::Float64
    two_level_mixing::Bool
    infer_inf_scale::Bool
    infer_inf_shape::Bool
    fixed_inf_scale::Float64
    fixed_inf_shape::Float64
    infer_latent_scale::Bool
    infer_latent_shape::Bool
    fixed_latent_scale::Float64
    fixed_latent_shape::Float64
    λ_ext::Float64
    prior_log_β_comm::Tuple{Float64, Float64}
    prior_log_β_house::Tuple{Float64, Float64}
    prior_log_inf_scale::Tuple{Float64, Float64}
    prior_log_inf_shape::Tuple{Float64, Float64}
    prior_log_latent_scale::Tuple{Float64, Float64}
    prior_log_latent_shape::Tuple{Float64, Float64}
    is_founder::Vector{Bool}
    founder_pos::Vector{Int}
    d_latent_idx::Vector{Int}
    e_latent_idx::Vector{Int}
    r_latent_idx::Vector{Int}
    r_eff_lo::Vector{Float64}
    n_zD::Int
    n_zE::Int
    n_ηR::Int
    n_esc_by_group::Vector{Int}
    log_mult_const::Float64
    dim::Int
    function SellkeStructuredSEIRPosterior(
        outbreak::StructuredSEIROutbreak;
        inf_family::Symbol = :weibull,
        latent_family::Symbol = :none,
        shed_a::Real = 3.0,
        shed_b::Real = 3.0,
        two_level_mixing::Bool = true,
        infer_inf_scale::Bool = true,
        infer_inf_shape::Bool = false,
        fixed_inf_scale::Real = 5.0,
        fixed_inf_shape::Real = 3.0,
        infer_latent_scale::Bool = false,
        infer_latent_shape::Bool = false,
        fixed_latent_scale::Real = 1.0,
        fixed_latent_shape::Real = 3.0,
        λ_ext::Real = 0.0,
        prior_log_β_comm::Tuple{Real, Real} = (0.0, 2.0),
        prior_log_β_house::Tuple{Real, Real} = (0.0, 2.0),
        prior_log_inf_scale::Tuple{Real, Real} = (0.0, 2.0),
        prior_log_inf_shape::Tuple{Real, Real} = (log(3.0), 1.0),
        prior_log_latent_scale::Tuple{Real, Real} = (0.0, 2.0),
        prior_log_latent_shape::Tuple{Real, Real} = (log(3.0), 1.0),
    )
        inf_family in (:dirac, :exponential, :weibull, :gamma) ||
            throw(ArgumentError("Unsupported inf_family=$inf_family."))
        latent_family in (:none, :dirac, :exponential, :weibull, :gamma) ||
            throw(ArgumentError("Unsupported latent_family=$latent_family."))
        sa = Float64(shed_a); sb = Float64(shed_b)
        (isfinite(sa) && isfinite(sb) && sa >= 3.0 && sb >= 3.0) ||
            throw(ArgumentError("Require finite shed_a >= 3.0 and shed_b >= 3.0."))
        inv_B = exp(-logbeta(sa, sb))

        inf_sh = infer_inf_shape && (inf_family in (:weibull, :gamma))
        lat_sc = infer_latent_scale && (latent_family !== :none)
        lat_sh = infer_latent_shape && (latent_family in (:weibull, :gamma))

        f_isc = Float64(fixed_inf_scale); f_ish = Float64(fixed_inf_shape)
        (isfinite(f_isc) && f_isc > 0.0 && isfinite(f_ish) && f_ish > 0.0) ||
            throw(ArgumentError("fixed_inf_scale and fixed_inf_shape must be finite and > 0."))
        f_lsc = Float64(fixed_latent_scale); f_lsh = Float64(fixed_latent_shape)
        if latent_family !== :none
            (isfinite(f_lsc) && f_lsc > 0.0 && isfinite(f_lsh) && f_lsh > 0.0) ||
                throw(ArgumentError("fixed_latent_scale and fixed_latent_shape must be finite and > 0 when latent_family !== :none."))
        end
        lext = Float64(λ_ext)
        (isfinite(lext) && lext >= 0.0) || throw(ArgumentError("λ_ext must be finite and >= 0."))

        for (nm, pr) in (
            ("prior_log_β_comm", prior_log_β_comm),
            ("prior_log_β_house", prior_log_β_house),
            ("prior_log_inf_scale", prior_log_inf_scale),
            ("prior_log_inf_shape", prior_log_inf_shape),
            ("prior_log_latent_scale", prior_log_latent_scale),
            ("prior_log_latent_shape", prior_log_latent_shape),
        )
            m, s = Float64(pr[1]), Float64(pr[2])
            (isfinite(m) && isfinite(s) && s > 0.0) ||
                throw(ArgumentError("$nm must have finite mean and positive finite SD."))
        end

        # C2 & M4: Validate founder infection/onset metadata coherence
        if latent_family === :none
            if outbreak.founder_infection_times !== nothing && outbreak.founder_onset_times !== nothing
                all(i -> isapprox(outbreak.founder_infection_times[i], outbreak.founder_onset_times[i]; atol = 1e-12),
                    eachindex(outbreak.founder_indices)) ||
                    throw(ArgumentError("When latent_family === :none, founder_infection_times and founder_onset_times must agree."))
            end
        else
            if outbreak.founder_infection_times !== nothing && outbreak.founder_onset_times === nothing
                throw(ArgumentError("When latent_family !== :none and founder_infection_times are supplied, founder_onset_times must also be supplied (or leave both nothing for the flat founder-time convention)."))
            end
        end

        n = length(outbreak.removal_times)
        G = length(outbreak.S0_by_group)
        is_f = falses(n)
        f_pos = zeros(Int, n)
        for (ii, k) in enumerate(outbreak.founder_indices)
            is_f[k] = true
            f_pos[k] = ii
        end

        has_known_f_ons = outbreak.founder_onset_times !== nothing ||
                          (latent_family === :none && outbreak.founder_infection_times !== nothing)
        has_known_f_inf = outbreak.founder_infection_times !== nothing

        # Reject singular Dirac + infer_scale with exact known founder duration
        if inf_family === :dirac && infer_inf_scale && has_known_f_ons
            for k in outbreak.founder_indices
                if outbreak.removal_lo[k] == outbreak.removal_hi[k]
                    throw(ArgumentError("Cannot infer Dirac inf_scale with exact known founder onset and removal times."))
                end
            end
        end
        if latent_family === :dirac && lat_sc && has_known_f_inf && has_known_f_ons
            throw(ArgumentError("Cannot infer Dirac latent_scale with exact known founder infection and onset times."))
        end

        d_lidx = zeros(Int, n)
        e_lidx = zeros(Int, n)
        r_lidx = zeros(Int, n)
        r_eff_lo = copy(outbreak.removal_lo)
        n_zD = 0; n_zE = 0; n_ηR = 0
        for k in 1:n
            is_known_dirac_founder = (is_f[k] && has_known_f_ons && inf_family === :dirac)
            # C3: Do NOT allocate η_R for known-onset Dirac founders (R = O + isc is deterministic!)
            if outbreak.removal_lo[k] < outbreak.removal_hi[k] && !is_known_dirac_founder
                if is_f[k] && has_known_f_ons
                    fp = f_pos[k]
                    ons_k = outbreak.founder_onset_times !== nothing ? outbreak.founder_onset_times[fp] : outbreak.founder_infection_times[fp]
                    r_eff_lo[k] = max(outbreak.removal_lo[k], ons_k)
                    r_eff_lo[k] < outbreak.removal_hi[k] ||
                        throw(ArgumentError("Founder $k onset time $ons_k must be < removal_hi $(outbreak.removal_hi[k])."))
                end
                n_ηR += 1
                r_lidx[k] = n_ηR
            end
            if inf_family !== :dirac && !(is_f[k] && has_known_f_ons)
                n_zD += 1
                d_lidx[k] = n_zD
            end
            if latent_family in (:exponential, :weibull, :gamma)
                if !(is_f[k] && has_known_f_inf && has_known_f_ons)
                    n_zE += 1
                    e_lidx[k] = n_zE
                end
            end
        end

        nsec_g = zeros(Int, G)
        bin_counts = Dict{Tuple{Int, Float64, Float64}, Int}()
        for k in 1:n
            if !is_f[k]
                g = outbreak.case_groups[k]
                nsec_g[g] += 1
                if outbreak.removal_lo[k] < outbreak.removal_hi[k]
                    key = (g, outbreak.removal_lo[k], outbreak.removal_hi[k])
                    bin_counts[key] = get(bin_counts, key, 0) + 1
                end
            end
        end
        n_esc_g = [outbreak.S0_by_group[g] - nsec_g[g] for g in 1:G]
        log_mult = 0.0
        for g in 1:G
            log_mult += loggamma(Float64(outbreak.S0_by_group[g] + 1)) -
                        loggamma(Float64(n_esc_g[g] + 1))
        end
        for cnt in values(bin_counts)
            if cnt > 1
                log_mult -= loggamma(Float64(cnt + 1))
            end
        end

        n_global = 1 + (two_level_mixing ? 1 : 0) + (infer_inf_scale ? 1 : 0) +
                   (inf_sh ? 1 : 0) + (lat_sc ? 1 : 0) + (lat_sh ? 1 : 0)
        dim = n_global + n_zD + n_zE + n_ηR

        return new(
            outbreak, inf_family, latent_family, sa, sb, inv_B, two_level_mixing,
            infer_inf_scale, inf_sh, f_isc, f_ish, lat_sc, lat_sh, f_lsc, f_lsh, lext,
            (Float64(prior_log_β_comm[1]), Float64(prior_log_β_comm[2])),
            (Float64(prior_log_β_house[1]), Float64(prior_log_β_house[2])),
            (Float64(prior_log_inf_scale[1]), Float64(prior_log_inf_scale[2])),
            (Float64(prior_log_inf_shape[1]), Float64(prior_log_inf_shape[2])),
            (Float64(prior_log_latent_scale[1]), Float64(prior_log_latent_scale[2])),
            (Float64(prior_log_latent_shape[1]), Float64(prior_log_latent_shape[2])),
            collect(is_f), f_pos, d_lidx, e_lidx, r_lidx, r_eff_lo, n_zD, n_zE, n_ηR,
            n_esc_g, log_mult, dim,
        )
    end
end

posterior_dim(p::SellkeStructuredSEIRPosterior) = p.dim

@inline function _obs_dur_logpdf_and_grads(fam::Symbol, x::Float64, sc::Float64, sh::Float64)
    (isfinite(x) && x > 0.0 && isfinite(sc) && sc > 0.0 && isfinite(sh) && sh > 0.0) ||
        return (lp = -Inf, dx = 0.0, d_lsc = 0.0, d_lsh = 0.0)
    if fam === :exponential
        u = x / sc
        lp = -log(sc) - u
        return (lp = lp, dx = -1.0 / sc, d_lsc = u - 1.0, d_lsh = 0.0)
    elseif fam === :weibull
        u = x / sc
        lu = log(u)
        ush = u^sh
        lp = log(sh) - log(sc) + (sh - 1.0) * lu - ush
        dx = (sh - 1.0 - sh * ush) / x
        d_lsc = sh * (ush - 1.0)
        d_lsh = 1.0 + sh * lu * (1.0 - ush)
        return (lp = lp, dx = dx, d_lsc = d_lsc, d_lsh = d_lsh)
    elseif fam === :gamma
        u = x / sc
        lp = (sh - 1.0) * log(x) - u - sh * log(sc) - loggamma(sh)
        dx = (sh - 1.0) / x - 1.0 / sc
        d_lsc = u - sh
        d_lsh = sh * (log(u) - digamma(sh))
        return (lp = lp, dx = dx, d_lsc = d_lsc, d_lsh = d_lsh)
    else
        return (lp = 0.0, dx = 0.0, d_lsc = 0.0, d_lsh = 0.0)
    end
end

function logdensity_and_gradient(p::SellkeStructuredSEIRPosterior, q::AbstractVector{<:Real})
    length(q) == p.dim || throw(DimensionMismatch("Expected q of length $(p.dim), got $(length(q))."))
    qf = Float64.(q)
    grad = zeros(Float64, p.dim)
    all(isfinite, qf) || return (logp = -Inf, grad = grad)

    ob = p.outbreak
    n = length(ob.removal_times)
    G = length(ob.S0_by_group)
    inv_N = 1.0 / Float64(ob.N_total)

    idx = 1
    idx_βC = idx; log_βC = qf[idx]; idx += 1
    βC = exp(log_βC)
    isfinite(βC) || return (logp = -Inf, grad = grad)

    idx_βH = 0; βH = 0.0; log_βH = 0.0
    if p.two_level_mixing
        idx_βH = idx; log_βH = qf[idx]; idx += 1
        βH = exp(log_βH)
        isfinite(βH) || return (logp = -Inf, grad = grad)
    end

    idx_isc = 0; log_isc = log(p.fixed_inf_scale)
    if p.infer_inf_scale
        idx_isc = idx; log_isc = qf[idx]; idx += 1
    end
    isc = exp(log_isc)

    idx_ish = 0; log_ish = log(p.fixed_inf_shape)
    if p.infer_inf_shape
        idx_ish = idx; log_ish = qf[idx]; idx += 1
    end
    ish = exp(log_ish)

    idx_lsc = 0; log_lsc = p.latent_family === :none ? 0.0 : log(p.fixed_latent_scale)
    if p.infer_latent_scale
        idx_lsc = idx; log_lsc = qf[idx]; idx += 1
    end
    lsc = p.latent_family === :none ? 0.0 : exp(log_lsc)

    idx_lsh = 0; log_lsh = p.latent_family === :none ? 0.0 : log(p.fixed_latent_shape)
    if p.infer_latent_shape
        idx_lsh = idx; log_lsh = qf[idx]; idx += 1
    end
    lsh = p.latent_family === :none ? 0.0 : exp(log_lsh)

    (isfinite(isc) && isc > 0.0 && isfinite(ish) && ish > 0.0) ||
        return (logp = -Inf, grad = grad)
    if p.latent_family !== :none
        (isfinite(lsc) && lsc > 0.0 && isfinite(lsh) && lsh > 0.0) ||
            return (logp = -Inf, grad = grad)
    end

    off_zD = idx - 1
    off_zE = off_zD + p.n_zD
    off_ηR = off_zE + p.n_zE

    logp = 0.0
    begin
        μ, σ = p.prior_log_β_comm
        d = (log_βC - μ) / σ
        logp += -0.5 * d * d - log(σ) - 0.5 * log(2.0 * pi)
        grad[idx_βC] += -d / σ
    end
    if p.two_level_mixing
        μ, σ = p.prior_log_β_house
        d = (log_βH - μ) / σ
        logp += -0.5 * d * d - log(σ) - 0.5 * log(2.0 * pi)
        grad[idx_βH] += -d / σ
    end
    if p.infer_inf_scale
        μ, σ = p.prior_log_inf_scale
        d = (log_isc - μ) / σ
        logp += -0.5 * d * d - log(σ) - 0.5 * log(2.0 * pi)
        grad[idx_isc] += -d / σ
    end
    if p.infer_inf_shape
        μ, σ = p.prior_log_inf_shape
        d = (log_ish - μ) / σ
        logp += -0.5 * d * d - log(σ) - 0.5 * log(2.0 * pi)
        grad[idx_ish] += -d / σ
    end
    if p.infer_latent_scale
        μ, σ = p.prior_log_latent_scale
        d = (log_lsc - μ) / σ
        logp += -0.5 * d * d - log(σ) - 0.5 * log(2.0 * pi)
        grad[idx_lsc] += -d / σ
    end
    if p.infer_latent_shape
        μ, σ = p.prior_log_latent_shape
        d = (log_lsh - μ) / σ
        logp += -0.5 * d * d - log(σ) - 0.5 * log(2.0 * pi)
        grad[idx_lsh] += -d / σ
    end

    has_known_f_ons = ob.founder_onset_times !== nothing ||
                      (p.latent_family === :none && ob.founder_infection_times !== nothing)
    has_known_f_inf = ob.founder_infection_times !== nothing

    # Resolve R_k (exact, deterministic known-onset Dirac founder, or sigmoid interval-censored)
    Rs = Vector{Float64}(undef, n)
    dR_dη = zeros(Float64, n)
    @inbounds for k in 1:n
        ri = p.r_latent_idx[k]
        if ri == 0
            Rs[k] = ob.removal_times[k]
        else
            η = qf[off_ηR + ri]
            lp_r = _ts_logit_logprobs(η)
            ρ_r = exp(lp_r.log_ρ)
            om_r = exp(lp_r.log_1mρ)
            lo_k = p.r_eff_lo[k]
            w = ob.removal_hi[k] - lo_k
            Rs[k] = lo_k + w * ρ_r
            dR_dη[k] = w * ρ_r * om_r
            # Exact change-of-variables Jacobian dR/dη for integrating over (lo_k, removal_hi[k]]
            logp += log(w) + lp_r.log_ρ + lp_r.log_1mρ
            grad[off_ηR + ri] += om_r - ρ_r
        end
    end

    Ds = Vector{Float64}(undef, n)
    Es = Vector{Float64}(undef, n)
    Os = Vector{Float64}(undef, n)
    Ts = Vector{Float64}(undef, n)

    dD_dlsc = zeros(Float64, n); dD_dlsh = zeros(Float64, n); dD_dz = zeros(Float64, n)
    dE_dlsc = zeros(Float64, n); dE_dlsh = zeros(Float64, n); dE_dz = zeros(Float64, n)
    gR_obs = zeros(Float64, n)
    is_det_known_f = falses(n)

    @inbounds for k in 1:n
        if p.is_founder[k] && has_known_f_ons
            fp = p.founder_pos[k]
            ons_k = ob.founder_onset_times !== nothing ? ob.founder_onset_times[fp] : ob.founder_infection_times[fp]
            if p.inf_family === :dirac
                # C3: deterministic R = ons_k + isc; check interval containment or exact match
                R_det = ons_k + isc
                if ob.removal_lo[k] < ob.removal_hi[k]
                    (ob.removal_lo[k] < R_det <= ob.removal_hi[k]) ||
                        return (logp = -Inf, grad = zeros(Float64, p.dim))
                else
                    tol = 16.0 * eps(max(1.0, isc, abs(ob.removal_times[k]), abs(ons_k)))
                    abs(R_det - ob.removal_times[k]) <= tol ||
                        return (logp = -Inf, grad = zeros(Float64, p.dim))
                end
                Rs[k] = R_det
                Ds[k] = isc
                Os[k] = ons_k
                is_det_known_f[k] = true
            else
                dk = Rs[k] - ons_k
                (isfinite(dk) && dk > 0.0) || return (logp = -Inf, grad = zeros(Float64, p.dim))
                obs_r = _obs_dur_logpdf_and_grads(p.inf_family, dk, isc, ish)
                isfinite(obs_r.lp) || return (logp = -Inf, grad = zeros(Float64, p.dim))
                logp += obs_r.lp
                gR_obs[k] += obs_r.dx
                if p.infer_inf_scale; grad[idx_isc] += obs_r.d_lsc; end
                if p.infer_inf_shape; grad[idx_ish] += obs_r.d_lsh; end
                Ds[k] = dk
                Os[k] = ons_k
            end
        elseif p.inf_family === :dirac
            Ds[k] = isc
            dD_dlsc[k] = isc
            Os[k] = Rs[k] - isc
        else
            di = p.d_latent_idx[k]
            zk = qf[off_zD + di]
            logp += -0.5 * zk * zk - 0.5 * log(2.0 * pi)
            grad[off_zD + di] += -zk
            dr = _ncp_dwell_and_derivs(p.inf_family, isc, ish, zk; need_shape_deriv = p.infer_inf_shape)
            (isfinite(dr.D) && dr.D > 0.0) || return (logp = -Inf, grad = zeros(Float64, p.dim))
            Ds[k] = dr.D
            dD_dlsc[k] = dr.d_log_scale
            dD_dlsh[k] = dr.d_log_shape
            dD_dz[k] = dr.d_z
            Os[k] = Rs[k] - dr.D
        end

        if p.latent_family === :none
            Es[k] = 0.0
            Ts[k] = Os[k]
        elseif p.is_founder[k] && has_known_f_inf && has_known_f_ons
            fp = p.founder_pos[k]
            ek = Os[k] - ob.founder_infection_times[fp]
            (isfinite(ek) && ek > 0.0) || return (logp = -Inf, grad = zeros(Float64, p.dim))
            if p.latent_family === :dirac
                tol = 16.0 * eps(max(1.0, lsc, abs(Os[k]), abs(ob.founder_infection_times[fp])))
                abs(ek - lsc) <= tol || return (logp = -Inf, grad = zeros(Float64, p.dim))
            else
                obs_e = _obs_dur_logpdf_and_grads(p.latent_family, ek, lsc, lsh)
                isfinite(obs_e.lp) || return (logp = -Inf, grad = zeros(Float64, p.dim))
                logp += obs_e.lp
                if p.infer_latent_scale; grad[idx_lsc] += obs_e.d_lsc; end
                if p.infer_latent_shape; grad[idx_lsh] += obs_e.d_lsh; end
            end
            Es[k] = ek
            Ts[k] = ob.founder_infection_times[fp]
        elseif p.latent_family === :dirac
            Es[k] = lsc
            dE_dlsc[k] = lsc
            Ts[k] = Os[k] - lsc
        else
            ei = p.e_latent_idx[k]
            zk = qf[off_zE + ei]
            logp += -0.5 * zk * zk - 0.5 * log(2.0 * pi)
            grad[off_zE + ei] += -zk
            er = _ncp_dwell_and_derivs(p.latent_family, lsc, lsh, zk; need_shape_deriv = p.infer_latent_shape)
            (isfinite(er.D) && er.D > 0.0) || return (logp = -Inf, grad = zeros(Float64, p.dim))
            Es[k] = er.D
            dE_dlsc[k] = er.d_log_scale
            dE_dlsh[k] = er.d_log_shape
            dE_dz[k] = er.d_z
            Ts[k] = Os[k] - er.D
        end
    end

    t0f = ob.t0; Tef = ob.T_end
    @inbounds for j in 1:n
        p.is_founder[j] && continue
        if !(t0f < Ts[j] <= Tef)
            return (logp = -Inf, grad = zeros(Float64, p.dim))
        end
    end

    αC = βC * inv_N
    sa = p.shed_a; sb = p.shed_b; inv_B = p.inv_B
    lext = p.λ_ext

    u0 = Vector{Float64}(undef, n)
    kr0_vec = Vector{NamedTuple{(:ψ, :dψ, :Ψ, :S), NTuple{4, Float64}}}(undef, n)
    @inbounds for k in 1:n
        uk0 = (t0f - Os[k]) / Ds[k]
        u0[k] = uk0
        kr0_vec[k] = _beta_ab_kernel(uk0, sa, sb, inv_B)
    end

    gT_rec = zeros(Float64, n)
    gO_src = zeros(Float64, n)
    gD_src = zeros(Float64, n)
    g_logβC = 0.0
    g_logβH = 0.0

    logp += p.log_mult_const

    @inbounds for j in 1:n
        p.is_founder[j] && continue
        gj = ob.case_groups[j]
        αH_j = p.two_level_mixing ? (βH / Float64(ob.N_by_group[gj])) : 0.0
        tj = Ts[j]

        hj = lext
        hj_C = 0.0
        hj_H = 0.0
        dhj_dTj = 0.0

        Hj = lext * (tj - t0f)
        Hj_C = 0.0
        Hj_H = 0.0

        for k in 1:n
            dk = Ds[k]
            ok = Os[k]
            uk = (tj - ok) / dk
            kr = _beta_ab_kernel(uk, sa, sb, inv_B)
            same_g = (ob.case_groups[k] == gj) && p.two_level_mixing

            if k != j
                coef = αC + (same_g ? αH_j : 0.0)
                hj += coef * kr.ψ
                hj_C += αC * kr.ψ
                if same_g; hj_H += αH_j * kr.ψ; end
                dhj_dTj += coef * (kr.dψ / dk)
            end

            dΨ = _beta_ab_cdf_diff(uk, kr, u0[k], kr0_vec[k])
            exp_k = dk * dΨ
            coef_H = αC + (same_g ? αH_j : 0.0)
            Hj += coef_H * exp_k
            Hj_C += αC * exp_k
            if same_g; Hj_H += αH_j * exp_k; end
        end

        (isfinite(hj) && hj > 0.0) || return (logp = -Inf, grad = zeros(Float64, p.dim))
        logp += log(hj) - Hj

        inv_hj = 1.0 / hj
        g_logβC += hj_C * inv_hj - Hj_C
        if p.two_level_mixing
            g_logβH += hj_H * inv_hj - Hj_H
        end

        gT_rec[j] += dhj_dTj * inv_hj - hj

        for k in 1:n
            dk = Ds[k]
            ok = Os[k]
            inv_dk = 1.0 / dk
            uk = (tj - ok) * inv_dk
            kr = _beta_ab_kernel(uk, sa, sb, inv_B)
            kr0 = kr0_vec[k]
            same_g = (ob.case_groups[k] == gj) && p.two_level_mixing
            coef = αC + (same_g ? αH_j : 0.0)

            if k != j
                w_h = coef * inv_hj
                gO_src[k] += w_h * (-kr.dψ * inv_dk)
                gD_src[k] += w_h * (-kr.dψ * uk * inv_dk)
            end

            dΨ = _beta_ab_cdf_diff(uk, kr, u0[k], kr0)
            gO_src[k] -= coef * (-kr.ψ + kr0.ψ)
            gD_src[k] -= coef * (dΨ - uk * kr.ψ + u0[k] * kr0.ψ)
        end
    end

    @inbounds for g in 1:G
        nesc = p.n_esc_by_group[g]
        nesc == 0 && continue
        fn = Float64(nesc)
        αH_g = p.two_level_mixing ? (βH / Float64(ob.N_by_group[g])) : 0.0

        Hg = lext * (Tef - t0f)
        Hg_C = 0.0
        Hg_H = 0.0
        for k in 1:n
            dk = Ds[k]
            ok = Os[k]
            uk = (Tef - ok) / dk
            kr = _beta_ab_kernel(uk, sa, sb, inv_B)
            kr0 = kr0_vec[k]
            same_g = (ob.case_groups[k] == g) && p.two_level_mixing
            coef = αC + (same_g ? αH_g : 0.0)

            dΨ = _beta_ab_cdf_diff(uk, kr, u0[k], kr0)
            exp_k = dk * dΨ
            Hg += coef * exp_k
            Hg_C += αC * exp_k
            if same_g; Hg_H += αH_g * exp_k; end

            gO_src[k] -= fn * coef * (-kr.ψ + kr0.ψ)
            gD_src[k] -= fn * coef * (dΨ - uk * kr.ψ + u0[k] * kr0.ψ)
        end
        logp -= fn * Hg
        g_logβC -= fn * Hg_C
        if p.two_level_mixing
            g_logβH -= fn * Hg_H
        end
    end

    grad[idx_βC] += g_logβC
    if p.two_level_mixing
        grad[idx_βH] += g_logβH
    end

    @inbounds for k in 1:n
        gR_k = gR_obs[k]
        if p.is_founder[k] && has_known_f_ons
            if is_det_known_f[k]
                # C3: R_k = O_k + isc, D_k = isc => source sensitivity flows directly into log_inf_scale
                if p.infer_inf_scale
                    grad[idx_isc] += gD_src[k] * isc
                end
            else
                gR_k += gD_src[k]
            end
        else
            gD_k = gD_src[k] - gO_src[k] - gT_rec[k]
            gR_k += gO_src[k] + gT_rec[k]
            if p.infer_inf_scale
                grad[idx_isc] += gD_k * dD_dlsc[k]
            end
            if p.infer_inf_shape
                grad[idx_ish] += gD_k * dD_dlsh[k]
            end
            di = p.d_latent_idx[k]
            if di > 0
                grad[off_zD + di] += gD_k * dD_dz[k]
            end
        end

        if p.latent_family !== :none && !(p.is_founder[k] && has_known_f_inf && has_known_f_ons)
            gE_k = -gT_rec[k]
            if p.infer_latent_scale
                grad[idx_lsc] += gE_k * dE_dlsc[k]
            end
            if p.infer_latent_shape
                grad[idx_lsh] += gE_k * dE_dlsh[k]
            end
            ei = p.e_latent_idx[k]
            if ei > 0
                grad[off_zE + ei] += gE_k * dE_dz[k]
            end
        end

        ri = p.r_latent_idx[k]
        if ri > 0
            grad[off_ηR + ri] += gR_k * dR_dη[k]
        end
    end

    if !isfinite(logp) || !all(isfinite, grad)
        return (logp = -Inf, grad = zeros(Float64, p.dim))
    end
    return (logp = logp, grad = grad)
end
