# ===========================================================================
# Experimental Research Modules (Milestone 5 — Explicitly Namespaced!)
# Accessible via `Sellke.Experimental`
# ===========================================================================

module Experimental

using Distributions
using ..Sellke: AbstractSellkeNoise, SellkeNoise, LANE_Q_IND, LANE_DWELL, draw_exp, draw_dwell, _balance_lowrank_factors

export LowRankMixing, lowrank_final_size,
       DSASpec, dsa_survival_curve, dsa_loglikelihood

# ---------------------------------------------------------------------------
# 1. Low-Rank Separable Geometric Clocks (w_i' * H(t) >= Q_i in R^R)
# ---------------------------------------------------------------------------

"""
    LowRankMixing(W_sus::Matrix{Float64}, W_inf::Matrix{Float64})

Experimental rank-`R` separable mixing structure for `N` individuals:
- `W_sus` (`N × R`, nonnegative): susceptibility factor loadings `w_{ir}`
- `W_inf` (`N × R`, nonnegative): infectivity factor loadings `v_{jr}`
Individual `i` accumulates cumulative hazard `A_i(t) = ∑_{r=1}^R w_{ir} H_r(t)`
and becomes infected when the hyperplane condition `w_i' H(t) >= Q_i` is crossed.
"""
struct LowRankMixing
    N::Int
    R::Int
    W_sus::Matrix{Float64}
    W_inf::Matrix{Float64}
    function LowRankMixing(W_sus::AbstractMatrix{<:Real}, W_inf::AbstractMatrix{<:Real})
        N1, R1 = size(W_sus)
        N2, R2 = size(W_inf)
        (N1 == N2 && R1 == R2 && N1 >= 1 && R1 >= 1) ||
            throw(ArgumentError("W_sus and W_inf must have matching (N, R) dimensions."))
        Ws = Float64.(W_sus)
        Wi = Float64.(W_inf)
        (all(x -> isfinite(x) && x >= 0.0, Ws) && all(x -> isfinite(x) && x >= 0.0, Wi)) ||
            throw(ArgumentError("LowRankMixing loadings must be finite and non-negative."))
        return new(N1, R1, Ws, Wi)
    end
end

"""
    lowrank_final_size(lr::LowRankMixing, initial_infected::Vector{Int},
                       dwell_dist::UnivariateDistribution;
                       noise::AbstractSellkeNoise = SellkeNoise(1, 1))

Exact least-closure final size for a rank-`R` separable Sellke epidemic:
each infected individual `j` contributes `ΔH_r = v_{jr} * τ_j` to shared hazard
coordinates `H ∈ R^R`; susceptible `i` is infected once `∑_r W_sus[i, r] * H_r >= Q_i`.
"""
function lowrank_final_size(lr::LowRankMixing,
                            initial_infected::AbstractVector{<:Integer},
                            dwell_dist::UnivariateDistribution;
                            noise::AbstractSellkeNoise = SellkeNoise(1, 1))
    N, R = lr.N, lr.R
    allunique(initial_infected) ||
        throw(ArgumentError("`initial_infected` contains duplicate indices."))
    W_sus, W_inf, col_shifts = _balance_lowrank_factors(lr.W_sus, lr.W_inf)
    infected = falses(N)
    Q = [draw_exp(noise, LANE_Q_IND, 1, 0, i) for i in 1:N]
    H = zeros(Float64, R)

    for j in initial_infected
        (1 <= j <= N) || throw(ArgumentError("Initial infected index $j out of 1:$N."))
        infected[j] = true
        τ = draw_dwell(noise, dwell_dist, UInt64(j), 0, 1)
        @inbounds for r in 1:R
            w = W_inf[j, r]
            if w != 0.0
                H[r] += w * τ
            end
        end
    end

    n_init = count(infected)
    changed = true
    while changed
        changed = false
        for i in 1:N
            infected[i] && continue
            pressure = 0.0
            @inbounds for r in 1:R
                w = W_sus[i, r]
                if w != 0.0
                    pressure += w * H[r]
                end
            end
            if pressure >= Q[i]
                infected[i] = true
                changed = true
                τ = draw_dwell(noise, dwell_dist, UInt64(i), 0, 1)
                @inbounds for r in 1:R
                    w = W_inf[i, r]
                    if w != 0.0
                        H[r] += w * τ
                    end
                end
            end
        end
    end

    total_inf = count(infected)
    H_out = Float64[col_shifts[r] == 0 ? H[r] : ldexp(H[r], col_shifts[r]) for r in 1:R]
    return (final_size = total_inf - n_init,
            total_ever_infected = total_inf,
            infected_mask = infected,
            hazard_coords = H_out)
end

# ---------------------------------------------------------------------------
# 2. Mean-Field Dynamic Survival Analysis (DSA — KhudaBukhsh et al. 2020–2023)
# ---------------------------------------------------------------------------

"""
    DSASpec(β::Float64, γ::Float64, ρ::Float64)

Mean-field Dynamic Survival Analysis (DSA) SIR specification:
- `β`: transmission rate
- `γ`: recovery rate
- `ρ`: initial infected-to-susceptible ratio `I(0) / S(0)`
"""
struct DSASpec
    β::Float64
    γ::Float64
    ρ::Float64
    function DSASpec(β::Real, γ::Real, ρ::Real)
        b, g, r = Float64(β), Float64(γ), Float64(ρ)
        (isfinite(b) && isfinite(g) && isfinite(r) && b >= 0.0 && g > 0.0 && r > 0.0) ||
            throw(ArgumentError("DSASpec requires finite β >= 0, γ > 0, ρ > 0."))
        return new(b, g, r)
    end
end

"""
    dsa_survival_curve(spec::DSASpec, t_grid::AbstractVector{<:Real}; dt_max = 1e-3)

Compute the exact mean-field DSA susceptible survival curve `S(t)` and infection
density `f_T(t) = -dS/dt = β * S(t) * I(t)` on `t_grid` via RK4 integration of the
limiting Sellke survival ODE:
`dS/dt = -β S I`, `dI/dt = β S I - γ I` with `S(0) = 1`, `I(0) = ρ`.
"""
function dsa_survival_curve(spec::DSASpec, t_grid::AbstractVector{<:Real};
                            dt_max::Float64 = 1e-3)
    (isfinite(dt_max) && dt_max > 0.0) ||
        throw(ArgumentError("dt_max must be finite and > 0; got $dt_max."))
    ts = Float64.(t_grid)
    (!isempty(ts) && all(isfinite, ts) && issorted(ts) && ts[1] >= 0.0) ||
        throw(ArgumentError("t_grid must be non-empty, finite, sorted, and >= 0."))
    if ts[end] > 0.0 && ts[end] + dt_max <= ts[end]
        throw(ArgumentError("dsa_survival_curve dt_max=$dt_max is below floating-point ulp at t_grid[end]=$(ts[end]); use a larger dt_max or smaller time horizon."))
    end

    β, γ = spec.β, spec.γ
    S = 1.0
    I = spec.ρ
    H = 0.0
    t = 0.0

    S_out = Vector{Float64}(undef, length(ts))
    I_out = Vector{Float64}(undef, length(ts))
    H_out = Vector{Float64}(undef, length(ts))
    f_out = Vector{Float64}(undef, length(ts))

    @inline function rk4_raw(s, i, h_cum, h)
        k1s = -β * s * i;                       k1i = β * s * i - γ * i;            k1h = β * i
        s2 = s + 0.5 * h * k1s;                 i2 = i + 0.5 * h * k1i
        k2s = -β * s2 * i2;                     k2i = β * s2 * i2 - γ * i2;         k2h = β * i2
        s3 = s + 0.5 * h * k2s;                 i3 = i + 0.5 * h * k2i
        k3s = -β * s3 * i3;                     k3i = β * s3 * i3 - γ * i3;         k3h = β * i3
        s4 = s + h * k3s;                       i4 = i + h * k3i
        k4s = -β * s4 * i4;                     k4i = β * s4 * i4 - γ * i4;         k4h = β * i4
        return (s + (h / 6.0) * (k1s + 2k2s + 2k3s + k4s),
                i + (h / 6.0) * (k1i + 2k2i + 2k3i + k4i),
                h_cum + (h / 6.0) * (k1h + 2k2h + 2k3h + k4h))
    end

    # Adaptive RK4 with step-doubling error & physical-bounds rejection
    h_cur = dt_max
    tol_abs = 1e-9
    for (idx, t_target) in enumerate(ts)
        while t < t_target
            rem = t_target - t
            h = min(h_cur, dt_max, rem)
            rate_scale = β * (S + I) + γ
            if rate_scale > 0.0 && h * rate_scale > 0.25
                h = min(h, 0.25 / rate_scale)
            end
            accepted = false
            s_acc = S; i_acc = I; h_acc = H
            while !accepted
                if !(isfinite(h) && h > 0.0) || (t + h <= t)
                    throw(ArgumentError("dsa_survival_curve step size underflowed at t=$t (dt_max=$dt_max, t_target=$t_target); use a smaller time range or larger dt_max."))
                end
                # Compare one full step vs two half steps for error & stability control
                s1, i1, h1 = rk4_raw(S, I, H, h)
                sm, im, hm = rk4_raw(S, I, H, 0.5 * h)
                s2, i2, h2 = rk4_raw(sm, im, hm, 0.5 * h)
                valid_phys = isfinite(s1) && isfinite(i1) && isfinite(h1) &&
                             isfinite(s2) && isfinite(i2) && isfinite(h2) &&
                             s2 >= -1e-9 && s2 <= S + 1e-9 &&
                             i2 >= -1e-9 && (s2 + i2) <= (S + I) + 1e-6 &&
                             h2 >= H - 1e-9
                err = valid_phys ? max(abs(s2 - s1), abs(i2 - i1)) : Inf
                scale = max(1.0, S, I)
                if valid_phys && err <= tol_abs * scale
                    s_acc = clamp(s2, 0.0, S)
                    i_acc = max(0.0, i2)
                    h_acc = max(H, h2)
                    accepted = true
                    if h < rem
                        if err < 0.05 * tol_abs * scale && h < dt_max
                            h_cur = min(dt_max, 1.5 * h)
                        else
                            h_cur = min(dt_max, h)
                        end
                    end
                else
                    h *= 0.5
                end
            end
            S, I, H = s_acc, i_acc, h_acc
            t = (h == rem) ? t_target : (t + h)
        end
        S_out[idx] = S
        I_out[idx] = I
        H_out[idx] = H
        f_out[idx] = β * S * I
    end

    return (t = ts, S = S_out, I = I_out, cum_hazard = H_out, infection_density = f_out)
end

"""
    dsa_loglikelihood(spec::DSASpec, infection_times::AbstractVector{<:Real}, T_obs::Real) -> Float64

KhudaBukhsh et al. (2020) mean-field Dynamic Survival Analysis (DSA) conditional
log-likelihood for observed infection times `0 < t_1 <= ... <= t_k <= T_obs`:
`ℓ_DSA(β, γ, ρ) = ∑_{i=1}^k log( f_T(t_i) / (1 - S(T_obs)) )`.
"""
function dsa_loglikelihood(spec::DSASpec,
                           infection_times::AbstractVector{<:Real},
                           T_obs::Real)::Float64
    T = Float64(T_obs)
    (isfinite(T) && T > 0.0) ||
        throw(ArgumentError("T_obs must be finite and > 0; got $T_obs."))
    times = sort(Float64.(infection_times))
    all(t -> isfinite(t) && 0.0 < t <= T, times) ||
        throw(ArgumentError("All infection times must be finite and satisfy 0 < t_i <= T_obs."))
    isempty(times) && return 0.0
    grid = vcat(times, Float64[T])
    res = dsa_survival_curve(spec, grid)
    # Use -expm1(-H(T)) to avoid catastrophic cancellation in 1 - S(T) at small T
    τ_T = -expm1(-res.cum_hazard[end])
    τ_T > 0.0 || return -Inf
    log_τ_T = log(τ_T)
    ll = 0.0
    for i in eachindex(times)
        fi = res.infection_density[i]
        fi > 0.0 || return -Inf
        ll += log(fi) - log_τ_T
    end
    return ll
end

end # module Experimental
