# ===========================================================================
# Continuous Waning Immunity & Age-Since-Recovery Susceptibility
# (Forien, Pang, Pardoux & Zotsa-Ngoufack, Ann. Appl. Probab. 2025; 2026)
# ===========================================================================
#
# Individual-based exact Sellke simulation with continuous waning immunity
# σ_i(t - T_i^rec), optional stochastic per-individual waning rates, optional
# repeat-infection immune boosting, age-of-infection infectivity kernels,
# deterministic age-structured PDE/Volterra FLLN limit (`waning_flln`), and
# exact scalar endemic equilibrium (`waning_endemic_equilibrium`).

"""
    AbstractWaningCurve

Abstract supertype for continuous waning-immunity susceptibility curves `a ↦ σ(a) >= 0`
as a function of time `a = t - T_rec >= 0` elapsed since recovery (or vaccination).
Callable directly as `curve(a)`.
"""
abstract type AbstractWaningCurve end

"""
    ExponentialWaning(ω::Real; max_sus::Real = 1.0)

Exponential waning immunity `σ(a) = max_sus * (1 - exp(-ω * a))`, with exact analytic
integral `∫_0^a σ(u) du = max_sus * (a - (1 - exp(-ω a)) / ω)`.
"""
struct ExponentialWaning <: AbstractWaningCurve
    ω::Float64
    max_sus::Float64
    function ExponentialWaning(ω::Real; max_sus::Real = 1.0)
        wf, mf = Float64(ω), Float64(max_sus)
        (isfinite(wf) && wf >= 0.0 && isfinite(mf) && mf >= 0.0) ||
            throw(ArgumentError("ExponentialWaning requires finite ω >= 0 and max_sus >= 0."))
        return new(wf, mf)
    end
end

@inline function (w::ExponentialWaning)(a::Real)::Float64
    af = Float64(a)
    (af <= 0.0 || w.ω == 0.0 || w.max_sus == 0.0) && return 0.0
    isinf(af) && return w.max_sus
    # R24-M23 / R27-L8: Exponent-aware product prevents ω*a subnormal precision loss or overflow/underflow
    wa = w.ω * af
    if wa < floatmin(Float64) || isinf(wa)
        mω, eω = frexp(w.ω); ma, ea = frexp(af)
        e_wa = eω + ea
        m_wa = mω * ma
        if e_wa < -20
            ms, es = frexp(w.max_sus)
            return ldexp(ms * m_wa, es + e_wa)
        end
        wa = ldexp(m_wa, e_wa)
    end
    if wa < 1e-4
        ms, es = frexp(w.max_sus); mw, ew = frexp(wa)
        return ldexp(ms * mw * (1.0 - wa * (0.5 - wa * (1.0 / 6.0 - wa / 24.0))), es + ew)
    end
    return w.max_sus * (-expm1(-wa))
end

"""
    HillWaning(a50::Real, p::Real = 2.0; max_sus::Real = 1.0)

Sigmoidal Hill waning immunity `σ(a) = max_sus * a^p / (a^p + a50^p)` modeling
delayed antibody decay with half-waning time `a50 > 0` and steepness `p > 0`.
"""
struct HillWaning <: AbstractWaningCurve
    a50::Float64
    p::Float64
    max_sus::Float64
    function HillWaning(a50::Real, p::Real = 2.0; max_sus::Real = 1.0)
        af, pf, mf = Float64(a50), Float64(p), Float64(max_sus)
        (isfinite(af) && af > 0.0 && isfinite(pf) && pf > 0.0 && isfinite(mf) && mf >= 0.0) ||
            throw(ArgumentError("HillWaning requires a50 > 0, p > 0, max_sus >= 0."))
        return new(af, pf, mf)
    end
end

@inline function (w::HillWaning)(a::Real)::Float64
    af = Float64(a)
    (af <= 0.0 || w.max_sus == 0.0) && return 0.0
    isinf(af) && return w.max_sus
    # R24-M23 / R25-M13: Log-domain evaluation with near-threshold log1p preserves adjacent-ULP discrimination
    log_ratio = (0.5 * w.a50 <= af <= 2.0 * w.a50) ? log1p((af - w.a50) / w.a50) : (log(af) - log(w.a50))
    lp = w.p * log_ratio
    if lp >= 0.0
        return w.max_sus / (1.0 + exp(-lp))
    end
    el = exp(lp)
    if el > 0.0
        return w.max_sus * (el / (1.0 + el))
    end
    return exp(log(w.max_sus) + lp)
end

"""
    DelayedExponentialWaning(delay::Real, ω::Real; max_sus::Real = 1.0)

Refractory-period waning immunity: complete protection (`σ(a) = 0`) for `a <= delay`,
followed by exponential waning `max_sus * (1 - exp(-ω * (a - delay)))` for `a > delay`.
"""
struct DelayedExponentialWaning <: AbstractWaningCurve
    delay::Float64
    ω::Float64
    max_sus::Float64
    function DelayedExponentialWaning(delay::Real, ω::Real; max_sus::Real = 1.0)
        df, wf, mf = Float64(delay), Float64(ω), Float64(max_sus)
        (isfinite(df) && df >= 0.0 && isfinite(wf) && wf >= 0.0 && isfinite(mf) && mf >= 0.0) ||
            throw(ArgumentError("DelayedExponentialWaning requires delay >= 0, ω >= 0, max_sus >= 0."))
        return new(df, wf, mf)
    end
end

@inline function (w::DelayedExponentialWaning)(a::Real)::Float64
    af = Float64(a)
    (af <= w.delay || w.ω == 0.0 || w.max_sus == 0.0) && return 0.0
    return ExponentialWaning(w.ω; max_sus = w.max_sus)(af - w.delay)
end

"""
    CallableWaning(fn; max_sus = Inf)

Wrap any user-supplied or `@susceptibility`-compiled callable `a -> σ(a)` as an
`AbstractWaningCurve`. Values are clamped to `[0.0, max_sus]`.
"""
struct CallableWaning{F} <: AbstractWaningCurve
    fn::F
    max_sus::Float64
    function CallableWaning(fn; max_sus::Real = Inf)
        mf = Float64(max_sus)
        (!isnan(mf) && mf >= 0.0) || throw(ArgumentError("max_sus must be non-NaN and >= 0."))
        return new{typeof(fn)}(fn, mf)
    end
end

@inline function (w::CallableWaning)(a::Real)::Float64
    af = Float64(a)
    af < 0.0 && return 0.0
    v = Float64(w.fn(af))
    v < 0.0 && return 0.0
    return v > w.max_sus ? w.max_sus : v
end

# Cumulative integral Σ(a) = ∫_0^a σ(u) du (exact analytic where available, GL8 fallback)
@inline function _waning_integral(w::ExponentialWaning, a::Float64)::Float64
    a <= 0.0 && return 0.0
    w.ω == 0.0 && return 0.0
    wa = w.ω * a
    if wa < 1e-5
        return w.max_sus * a * (0.5 * wa - (wa * wa) / 6.0)
    end
    return w.max_sus * (a + expm1(-wa) / w.ω)
end

@inline function _waning_integral(w::DelayedExponentialWaning, a::Float64)::Float64
    a <= w.delay && return 0.0
    u = a - w.delay
    w.ω == 0.0 && return 0.0
    wu = w.ω * u
    if wu < 1e-5
        return w.max_sus * u * (0.5 * wu - (wu * wu) / 6.0)
    end
    return w.max_sus * (u + expm1(-wu) / w.ω)
end

# 4-point Gauss-Legendre on [a0, a1]
const _GL4_X = (-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526)
const _GL4_W = (0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538)

@inline function _exp_waning_span(max_sus::Float64, ω::Float64, u0::Float64, u1::Float64)::Float64
    du = u1 - u0
    (du <= 0.0 || ω == 0.0 || max_sus == 0.0) && return 0.0
    # R24-M23: Overflow/underflow-safe span integral using du * (1 + e0 * expm1(-wdu) / wdu)
    mω, eω = frexp(ω); mdu, edu = frexp(du)
    wdu = ldexp(mω * mdu, eω + edu)
    wu0 = if u0 <= 0.0
        0.0
    else
        mu0, eu0 = frexp(u0)
        ldexp(mω * mu0, eω + eu0)
    end
    e0 = exp(-wu0)
    avg_fac = if wdu < 1e-4
        if wu0 < 1e-17 && wdu < 1e-17
            # R26-M20: Small-argument exponent-safe path: max_sus * ω * du * (u0 + 0.5 * du)
            # Covers both wu0 == wdu == 0 and tiny subnormal wdu where 0.5 * wdu flushes to 0.
            ms, es = frexp(max_sus)
            if u0 <= 0.0
                return ldexp(ms * mω * (mdu * mdu), es + eω + 2 * edu - 1)
            elseif u0 >= 4.0 * floatmin(Float64)
                u_mid = _safe_midpoint(u0, u1)
                mm, em = frexp(u_mid)
                return ldexp(ms * mω * mdu * mm, es + eω + edu + em)
            else
                # Tiny subnormal u0: scale up via ldexp before averaging to avoid 0.5*u0 flush
                mu0, eu0 = frexp(u0); mu1, eu1 = frexp(u1)
                eh = max(eu0, eu1)
                u_mid_s = 0.5 * (ldexp(mu0, eu0 - eh) + ldexp(mu1, eu1 - eh))
                mm, em = frexp(u_mid_s)
                return ldexp(ms * mω * mdu * mm, es + eω + edu + eh + em)
            end
        end
        (-expm1(-wu0)) + e0 * (0.5 * wdu - (wdu * wdu) / 6.0 + (wdu * wdu * wdu) / 24.0)
    else
        1.0 + e0 * (expm1(-wdu) / wdu)
    end
    avg_fac <= 0.0 && return 0.0
    ms, es = frexp(max_sus); mf, ef = frexp(avg_fac)
    return ldexp(ms * mdu * mf, es + edu + ef)
end

@inline function _waning_interval_integral(w::ExponentialWaning, a0::Float64, a1::Float64)::Float64
    a1 <= a0 && return 0.0
    return _exp_waning_span(w.max_sus, w.ω, max(0.0, a0), max(0.0, a1))
end
@inline function _waning_interval_integral(w::DelayedExponentialWaning, a0::Float64, a1::Float64)::Float64
    a1 <= a0 && return 0.0
    return _exp_waning_span(w.max_sus, w.ω, max(0.0, a0 - w.delay), max(0.0, a1 - w.delay))
end
@inline function _waning_gl4_panel(fn, a::Float64, b::Float64)::Float64
    mid = _safe_midpoint(a, b)
    half = 0.5 * (b - a)
    acc = 0.0
    @inbounds for q in 1:4
        acc += _GL4_W[q] * fn(mid + half * _GL4_X[q])
    end
    return half * acc
end

# R27-H7: Adaptive composite 4-point Gauss-Legendre with support-boundary kink bisection so narrow
# late-onset ramps or localized features on CallableWaning / HillWaning are resolved to high precision.
function _waning_adapt_gl4(fn, a0::Float64, a1::Float64)::Float64
    a1 <= a0 && return 0.0
    function _rec(a::Float64, b::Float64, i1::Float64, fa::Float64, fb::Float64, depth::Int)::Float64
        mid = _safe_midpoint(a, b)
        (mid <= a || mid >= b) && return i1
        fm = fn(mid)
        il = _waning_gl4_panel(fn, a, mid)
        ir = _waning_gl4_panel(fn, mid, b)
        i2 = il + ir
        if i2 == 0.0 && max(fa, fb, fm) * (b - a) < floatmin(Float64)
            return 0.0
        end
        tol = 1e-11 * abs(i2)
        # Bisect across zero-to-nonzero support boundaries (e.g., delayed ramps) to isolate kinks exactly
        has_onset_kink = ((fa == 0.0) != (fb == 0.0)) ||
                         (i2 == 0.0 && (fa > 0.0 || fb > 0.0 || fm > 0.0)) ||
                         (i1 == 0.0 && i2 > 0.0)
        max_d = has_onset_kink ? 40 : 14
        if depth >= max_d || (!has_onset_kink && abs(i2 - i1) <= tol) ||
           (b - a) <= 16.0 * eps(max(abs(a), abs(b), floatmin(Float64)))
            return i2
        end
        return _rec(a, mid, il, fa, fm, depth + 1) + _rec(mid, b, ir, fm, fb, depth + 1)
    end
    n_init = 8
    span = a1 - a0
    acc = 0.0
    fa_p = fn(a0)
    for p_idx in 1:n_init
        pa = p_idx == 1 ? a0 : (a0 + (p_idx - 1) * (span / n_init))
        pb = p_idx == n_init ? a1 : (a0 + p_idx * (span / n_init))
        fb_p = fn(pb)
        acc += _rec(pa, pb, _waning_gl4_panel(fn, pa, pb), fa_p, fb_p, 0)
        fa_p = fb_p
    end
    return acc
end

@inline function _waning_interval_integral(w::AbstractWaningCurve, a0::Float64, a1::Float64)::Float64
    a1 <= a0 && return 0.0
    return _waning_adapt_gl4(w, a0, a1)
end

@inline function _waning_asymptotic_sus(w::AbstractWaningCurve; scale_ref::Float64 = 1.0)::Float64
    if w isa ExponentialWaning || w isa DelayedExponentialWaning
        return w.ω == 0.0 ? 0.0 : w.max_sus
    elseif w isa HillWaning
        return w.max_sus
    end
    # Time-unit-invariant geometric age probe for general CallableWaning
    s0 = max(isfinite(scale_ref) && scale_ref > 0.0 ? scale_ref : 1.0, 1.0)
    v_prev = NaN
    v_best = 0.0
    for k in 0:60
        ak = s0 * (10.0 ^ k)
        (isfinite(ak) && ak < 1e150) || break
        vk = try Float64(w(ak)) catch; NaN end
        isfinite(vk) || break
        v_best = vk
        if k >= 3 && isfinite(v_prev) && abs(vk - v_prev) <= 1e-12 * max(abs(vk), abs(v_prev))
            # If still 0 at small scale, keep probing further in case of a long refractory delay
            if vk > 0.0 || k >= 18
                return vk
            end
        end
        v_prev = vk
    end
    return v_best
end

# ---------------------------------------------------------------------------
# SellkeWaning Algorithm & WaningSellkeSolution
# ---------------------------------------------------------------------------

"""
    SellkeWaning(; dt_max = 0.25, boost_factor = 1.0, waning_rate_dist = nothing,
                   maxevents = 1_000_000)

Continuous-time exact Sellke algorithm for epidemics with continuous waning immunity
(`@susceptibility R(a) = ...` or `AbstractWaningCurve`), supporting arbitrary
non-exponential infectious periods, `@infectivity` kernels, stochastic per-individual
waning-speed multipliers (`waning_rate_dist`), and repeat-infection immune boosting
(`boost_factor ∈ (0, 1]`, scaling post-infection susceptibility by `boost_factor^(m - 1)`).
"""
struct SellkeWaning <: AbstractSellkeAlgorithm
    dt_max::Float64
    boost_factor::Float64
    waning_rate_dist::Union{Nothing, UnivariateDistribution}
    maxevents::Int
    function SellkeWaning(; dt_max::Real = 0.25,
                            boost_factor::Real = 1.0,
                            waning_rate_dist::Union{Nothing, UnivariateDistribution} = nothing,
                            maxevents::Integer = 1_000_000)
        dtf = Float64(dt_max)
        bf = Float64(boost_factor)
        me = Int(maxevents)
        (isfinite(dtf) && dtf > 0.0) || throw(ArgumentError("dt_max must be finite and > 0."))
        (isfinite(bf) && 0.0 <= bf <= 1.0) || throw(ArgumentError("boost_factor must lie in [0, 1]."))
        if waning_rate_dist !== nothing
            Float64(Distributions.minimum(waning_rate_dist)) >= 0.0 ||
                throw(ArgumentError("waning_rate_dist must have non-negative support (>= 0)."))
        end
        me >= 1 || throw(ArgumentError("maxevents must be >= 1."))
        return new(dtf, bf, waning_rate_dist, me)
    end
end

"""
    WaningSellkeSolution

Trajectory output of `simulate_waning` and `solve(prob, SellkeWaning(...))`:
- `t`: saved time grid
- `S_naive`: count of never-infected susceptibles at each saved time
- `I`: count of currently infectious individuals
- `R_waning`: count of recovered / waning-immune individuals
- `S_eff`: total instantaneous effective susceptibility `S_naive + ∑_{i ∈ R} σ_i(t - T_i^rec)`
- `total_infections`: cumulative total infection events (primary + reinfections)
- `total_reinfections`: cumulative reinfection events (`m_i >= 2`)
- `infection_counts`: per-agent total infection count vector (length `N`)
- `retcode`: `SciMLBase.ReturnCode.T`
- `noise`: noise tape used
"""
struct WaningSellkeSolution
    t::Vector{Float64}
    S_naive::Vector{Int}
    I::Vector{Int}
    R_waning::Vector{Int}
    S_eff::Vector{Float64}
    total_infections::Int
    total_reinfections::Int
    infection_counts::Vector{Int}
    retcode::SciMLBase.ReturnCode.T
    noise::AbstractSellkeNoise
end

function Base.show(io::IO, s::WaningSellkeSolution)
    println(io, "WaningSellkeSolution (retcode=$(s.retcode), points=$(length(s.t)), total_inf=$(s.total_infections), reinfections=$(s.total_reinfections))")
    if !isempty(s.t)
        println(io, "  Final state at t=$(round(s.t[end]; digits=2)): S_naive=$(s.S_naive[end]), I=$(s.I[end]), R_waning=$(s.R_waning[end]), S_eff=$(round(s.S_eff[end]; digits=2))")
    end
end

"""
    simulate_waning(S0::Integer, I0::Integer, β::Real,
                    dwell_dist::UnivariateDistribution,
                    waning_curve::AbstractWaningCurve,
                    tspan::Tuple{Real, Real};
                    R0_init = 0,
                    dt_max = 0.25,
                    saveat = nothing,
                    boost_factor = 1.0,
                    waning_rate_dist = nothing,
                    infectivity = nothing,
                    noise = SellkeNoise(1, 1),
                    maxevents = 1_000_000) -> WaningSellkeSolution

Exact continuous-time Sellke simulation of an individual-based epidemic with continuous
waning immunity `σ_i(t - T_i^rec)` (Forien, Pang, Pardoux & Zotsa-Ngoufack 2025).
"""
function simulate_waning(S0::Integer, I0::Integer, β::Real,
                         dwell_dist::UnivariateDistribution,
                         waning_curve::AbstractWaningCurve,
                         tspan::Tuple{Real, Real};
                         R0_init::Integer = 0,
                         dt_max::Real = 0.25,
                         saveat = nothing,
                         boost_factor::Real = 1.0,
                         waning_rate_dist::Union{Nothing, UnivariateDistribution} = nothing,
                         infectivity = nothing,
                         noise::AbstractSellkeNoise = SellkeNoise(1, 1),
                         maxevents::Integer = 1_000_000)::WaningSellkeSolution
    s0 = Int(S0); i0 = Int(I0); r0 = Int(R0_init)
    N = s0 + i0 + r0
    (s0 >= 0 && i0 >= 0 && r0 >= 0 && N >= 1) ||
        throw(ArgumentError("Requires non-negative S0, I0, R0_init with N >= 1."))
    βf = Float64(β)
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    dtf = Float64(dt_max)
    bf = Float64(boost_factor)
    (isfinite(βf) && βf >= 0.0 && isfinite(t0) && isfinite(t1) && t1 >= t0 && dtf > 0.0) ||
        throw(ArgumentError("Invalid β, tspan, or dt_max."))
    (0.0 <= bf <= 1.0) || throw(ArgumentError("boost_factor must lie in [0, 1]."))

    # Agent states: 0 = naive S, 1 = infectious I, 2 = waning R
    state = Vector{Int8}(undef, N)
    inf_count = zeros(Int, N)
    enter_t = zeros(Float64, N)
    rec_t = zeros(Float64, N)
    q_rem = zeros(Float64, N)
    w_speed = ones(Float64, N)

    if waning_rate_dist !== nothing
        Float64(Distributions.minimum(waning_rate_dist)) >= 0.0 ||
            throw(ArgumentError("waning_rate_dist must have non-negative support (>= 0)."))
        for i in 1:N
            w_speed[i] = draw_from_dist(noise, LANE_HET_SUS, waning_rate_dist, i, 0, 1)
        end
    end

    # Recovery event priority queue: (t_rec, agent_id)
    rec_heap = DataStructures.BinaryMinHeap{Tuple{Float64, Int}}()
    active_inf = Int[]

    for i in 1:s0
        state[i] = Int8(0)
        q_rem[i] = draw_exp(noise, LANE_Q_IND, i, 0, 1)
    end
    for k in 1:i0
        i = s0 + k
        state[i] = Int8(1)
        inf_count[i] = 1
        enter_t[i] = t0
        τ = draw_dwell(noise, dwell_dist, UInt64(i), 0, 1)
        push!(rec_heap, (t0 + τ, i))
        push!(active_inf, i)
    end
    for k in 1:r0
        i = s0 + i0 + k
        state[i] = Int8(2)
        inf_count[i] = 1
        rec_t[i] = t0
        q_rem[i] = draw_exp(noise, LANE_REENTRY, i, 1, 1)
    end

    n_S = s0
    n_I = i0
    n_R = r0
    tot_inf = 0
    tot_reinf = 0
    n_events = 0

    @inline function foi_at(t_cur::Float64)::Float64
        n_I == 0 && return 0.0
        if infectivity === nothing
            return βf * (Float64(n_I) / Float64(N))
        end
        acc = 0.0
        @inbounds for j in active_inf
            acc += max(0.0, Float64(infectivity(t_cur - enter_t[j])))
        end
        return βf * (acc / Float64(N))
    end

    @inline function sus_at(i::Int, t_cur::Float64)::Float64
        st = state[i]
        st == Int8(1) && return 0.0
        st == Int8(0) && return 1.0
        a = max(0.0, t_cur - rec_t[i]) * w_speed[i]
        m = inf_count[i]
        boost = (bf == 1.0 || m <= 1) ? 1.0 : bf^(m - 1)
        return boost * waning_curve(a)
    end

    @inline function total_s_eff(t_cur::Float64)::Float64
        acc = Float64(n_S)
        @inbounds for i in 1:N
            if state[i] == Int8(2)
                acc += sus_at(i, t_cur)
            end
        end
        return acc
    end

    # Compute hazard increment ΔA_i over [t_a, t_b] (exact for constant FOI, GL4 when infectivity varies)
    @inline function hazard_inc(i::Int, t_a::Float64, t_b::Float64, λ_const::Float64)::Float64
        dt_ab = t_b - t_a
        dt_ab <= 0.0 && return 0.0
        st = state[i]
        st == Int8(1) && return 0.0
        if infectivity === nothing
            λ_const <= 0.0 && return 0.0
            st == Int8(0) && return λ_const * dt_ab
            sp = w_speed[i]
            m = inf_count[i]
            boost = (bf == 1.0 || m <= 1) ? 1.0 : bf^(m - 1)
            boost == 0.0 && return 0.0
            sp == 0.0 && return λ_const * boost * waning_curve(0.0) * dt_ab
            # R24-M5: Integrate directly in calendar time u = t - rec_t[i] without dividing by tiny/subnormal sp
            u0 = max(0.0, t_a - rec_t[i])
            u1 = max(0.0, t_b - rec_t[i])
            time_int = if waning_curve isa ExponentialWaning
                mω, eω = frexp(waning_curve.ω); msp, esp = frexp(sp)
                ω_eff = ldexp(mω * msp, eω + esp)
                if ω_eff > 0.0 && isfinite(ω_eff)
                    _exp_waning_span(waning_curve.max_sus, ω_eff, u0, u1)
                elseif isinf(ω_eff)
                    waning_curve.max_sus * (u1 - u0)
                else
                    # Exact subnormal small-argument integral: max_sus * ω * sp * (u1 - u0) * (u0 + u1) / 2
                    ms, es = frexp(waning_curve.max_sus)
                    m_du, e_du = frexp(u1 - u0)
                    if u0 >= 4.0 * floatmin(Float64)
                        u_mid = _safe_midpoint(u0, u1)
                        m_su, e_su = frexp(u_mid)
                        ldexp(ms * mω * msp * m_du * m_su, es + eω + esp + e_du + e_su)
                    elseif u0 <= 0.0
                        ldexp(ms * mω * msp * (m_du * m_du), es + eω + esp + 2 * e_du - 1)
                    else
                        mu0, eu0 = frexp(u0); mu1, eu1 = frexp(u1)
                        eh = max(eu0, eu1)
                        m_su, e_su = frexp(0.5 * (ldexp(mu0, eu0 - eh) + ldexp(mu1, eu1 - eh)))
                        ldexp(ms * mω * msp * m_du * m_su, es + eω + esp + e_du + eh + e_su)
                    end
                end
            else
                a0 = u0 * sp
                a1 = u1 * sp
                da = a1 - a0
                if isfinite(da) && da > floatmin(Float64) * 1e6 && isfinite(a1)
                    # Safe normalized average (integral / da) * dt_ab avoids λ_const * boost / sp overflow
                    (_waning_interval_integral(waning_curve, a0, a1) / da) * dt_ab
                else
                    _waning_adapt_gl4(u_val -> waning_curve(u_val * sp), u0, u1)
                end
            end
            time_int <= 0.0 && return 0.0
            ml, el = frexp(λ_const); mb, eb = frexp(boost); mt, et = frexp(time_int)
            return ldexp(ml * mb * mt, el + eb + et)
        else
            g_inf(tq) = sus_at(i, tq) * foi_at(tq)
            qb = _QUAD_BACKEND[]
            if qb !== nothing
                val_q = Float64(qb(g_inf, t_a, t_b, 0.0, 1e-9))
                if val_q > 0.0 || (g_inf(t_a) <= 0.0 && g_inf(t_b) <= 0.0 && g_inf(_safe_midpoint(t_a, t_b)) <= 0.0)
                    return val_q
                end
            end
            return _waning_adapt_gl4(g_inf, t_a, t_b)
        end
    end

    # Drain zero-duration founder recoveries (e.g., Dirac(0.0)) before initial t0 save
    retcode = SciMLBase.ReturnCode.Success
    while !isempty(rec_heap) && first(rec_heap)[1] <= t0
        if n_events >= maxevents
            retcode = SciMLBase.ReturnCode.MaxIters
            break
        end
        _, j = pop!(rec_heap)
        state[j] == Int8(1) || continue
        state[j] = Int8(2)
        rec_t[j] = t0
        n_I -= 1
        n_R += 1
        n_events += 1
        pos = findfirst(==(j), active_inf)
        if pos !== nothing
            active_inf[pos] = active_inf[end]
            pop!(active_inf)
        end
        q_rem[j] = draw_exp(noise, LANE_REENTRY, j, inf_count[j], 1)
    end

    # Setup validated save grid filtered to [t0, t1]
    save_grid = _build_save_grid(saveat, t0, t1)

    ts_out = Float64[]
    S_out = Int[]
    I_out = Int[]
    R_out = Int[]
    Seff_out = Float64[]
    save_idx = 1
    if save_grid === nothing
        push!(ts_out, t0); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
        push!(Seff_out, total_s_eff(t0))
    else
        while save_idx <= length(save_grid) && save_grid[save_idx] <= t0
            tg = save_grid[save_idx]
            push!(ts_out, tg); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
            push!(Seff_out, total_s_eff(tg))
            save_idx += 1
        end
    end

    t = t0

    while retcode === SciMLBase.ReturnCode.Success && t < t1
        if n_I == 0
            # Absorbed: flush remaining save points or t1
            if save_grid !== nothing
                while save_idx <= length(save_grid)
                    tg = save_grid[save_idx]
                    push!(ts_out, tg); push!(S_out, n_S); push!(I_out, 0); push!(R_out, n_R)
                    push!(Seff_out, total_s_eff(tg))
                    save_idx += 1
                end
            elseif isempty(ts_out) || ts_out[end] < t1
                push!(ts_out, t1); push!(S_out, n_S); push!(I_out, 0); push!(R_out, n_R)
                push!(Seff_out, total_s_eff(t1))
            end
            break
        end

        t_next_rec = isempty(rec_heap) ? Inf : first(rec_heap)[1]
        t_step_end = min(t + dtf, t_next_rec, t1)
        if t_step_end <= t && t_next_rec > t
            throw(DomainError(dtf, "simulate_waning time step dt_max=$dtf is below Float64 resolution at t=$t (t + dt_max == t); cannot advance toward t1=$t1."))
        end

        λ_c = infectivity === nothing ? foi_at(t) : 0.0

        # Check whether any non-infectious individual crosses Q_rem inside (t, t_step_end]
        earliest_t = Inf
        earliest_i = 0
        @inbounds for i in 1:N
            state[i] == Int8(1) && continue
            dA = hazard_inc(i, t, t_step_end, λ_c)
            if dA >= q_rem[i] && (dA > 0.0 || (q_rem[i] == 0.0 && sus_at(i, t) * foi_at(t) > 0.0))
                # Solve monotone crossing time t* ∈ [t, t_step_end]
                t_cross = if state[i] == Int8(0) && infectivity === nothing
                    λ_c > 0.0 ? clamp(t + q_rem[i] / λ_c, t, t_step_end) : t_step_end
                else
                    qr = q_rem[i]
                    f_cross(tc) = hazard_inc(i, t, tc, λ_c) - qr
                    if f_cross(t) >= 0.0
                        t
                    elseif f_cross(t_step_end) <= 0.0
                        t_step_end
                    else
                        Roots.find_zero(f_cross, (t, t_step_end), Roots.Brent())
                    end
                end
                if t_cross < earliest_t
                    earliest_t = t_cross
                    earliest_i = i
                end
            end
        end

        if earliest_i > 0
            # Flush any saveat points strictly before the infection event at `earliest_t`
            if save_grid !== nothing
                while save_idx <= length(save_grid) && save_grid[save_idx] < earliest_t
                    tg = save_grid[save_idx]
                    push!(ts_out, tg); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
                    push!(Seff_out, total_s_eff(tg))
                    save_idx += 1
                end
            end
            if n_events >= maxevents
                retcode = SciMLBase.ReturnCode.MaxIters
                break
            end
            # Advance all surviving non-infectious individuals' q_rem to earliest_t
            @inbounds for i in 1:N
                (state[i] == Int8(1) || i == earliest_i) && continue
                q_rem[i] = max(0.0, q_rem[i] - hazard_inc(i, t, earliest_t, λ_c))
            end
            t = earliest_t
            # Commit `earliest_i` and drain any simultaneous tied infections (q_rem == 0.0) at `t`
            cur_i = earliest_i
            hit_max_ev = false
            while cur_i > 0
                if cur_i != earliest_i && n_events >= maxevents
                    retcode = SciMLBase.ReturnCode.MaxIters
                    hit_max_ev = true
                    break
                end
                was_naive = state[cur_i] == Int8(0)
                state[cur_i] = Int8(1)
                inf_count[cur_i] += 1
                enter_t[cur_i] = t
                if was_naive
                    n_S -= 1
                else
                    n_R -= 1
                    tot_reinf += 1
                end
                n_I += 1
                tot_inf += 1
                n_events += 1
                τ = draw_dwell(noise, dwell_dist, UInt64(cur_i), inf_count[cur_i] - 1, 1)
                push!(rec_heap, (t + τ, cur_i))
                push!(active_inf, cur_i)
                if save_grid === nothing
                    push!(ts_out, t); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
                    push!(Seff_out, total_s_eff(t))
                end
                # Find next tied susceptible with q_rem == 0.0 at `t`
                cur_i = 0
                @inbounds for j in 1:N
                    if state[j] != Int8(1) && q_rem[j] == 0.0 && sus_at(j, t) > 0.0
                        cur_i = j
                        break
                    end
                end
            end
            # Drain any simultaneous recoveries whose scheduled timestamp is at or before `t` (never past `t1`)
            rec_fired_tie = false
            while !hit_max_ev && !isempty(rec_heap) && first(rec_heap)[1] <= t
                if n_events >= maxevents
                    retcode = SciMLBase.ReturnCode.MaxIters
                    hit_max_ev = true
                    break
                end
                _, j = pop!(rec_heap)
                state[j] == Int8(1) || continue
                state[j] = Int8(2)
                rec_t[j] = t
                n_I -= 1
                n_R += 1
                n_events += 1
                rec_fired_tie = true
                pos = findfirst(==(j), active_inf)
                if pos !== nothing
                    active_inf[pos] = active_inf[end]
                    pop!(active_inf)
                end
                q_rem[j] = draw_exp(noise, LANE_REENTRY, j, inf_count[j], 1)
            end
            if save_grid !== nothing
                while save_idx <= length(save_grid) && save_grid[save_idx] <= t
                    tg = save_grid[save_idx]
                    push!(ts_out, tg); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
                    push!(Seff_out, total_s_eff(tg))
                    save_idx += 1
                end
            elseif rec_fired_tie
                push!(ts_out, t); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
                push!(Seff_out, total_s_eff(t))
            end
            if hit_max_ev
                break
            end
        else
            # Flush any saveat points strictly before `t_step_end` before draining recoveries at `t_step_end`
            if save_grid !== nothing
                while save_idx <= length(save_grid) && save_grid[save_idx] < t_step_end
                    tg = save_grid[save_idx]
                    push!(ts_out, tg); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
                    push!(Seff_out, total_s_eff(tg))
                    save_idx += 1
                end
            end
            # No infection in [t, t_step_end]: advance all q_rem to t_step_end
            @inbounds for i in 1:N
                state[i] == Int8(1) && continue
                q_rem[i] = max(0.0, q_rem[i] - hazard_inc(i, t, t_step_end, λ_c))
            end
            t = t_step_end

            # Drain all recoveries occurring at or before `t` (never pulling future events past `t` / `t1`)
            rec_fired = false
            hit_max_rec = false
            while !isempty(rec_heap) && first(rec_heap)[1] <= t
                if n_events >= maxevents
                    retcode = SciMLBase.ReturnCode.MaxIters
                    hit_max_rec = true
                    break
                end
                _, j = pop!(rec_heap)
                state[j] == Int8(1) || continue
                state[j] = Int8(2)
                rec_t[j] = t
                n_I -= 1
                n_R += 1
                n_events += 1
                rec_fired = true
                # Remove j from active_inf (swap-pop O(1) after find)
                pos = findfirst(==(j), active_inf)
                if pos !== nothing
                    active_inf[pos] = active_inf[end]
                    pop!(active_inf)
                end
                # Draw fresh reinfection threshold keyed by (j, inf_count[j])
                q_rem[j] = draw_exp(noise, LANE_REENTRY, j, inf_count[j], 1)
            end
            if save_grid !== nothing
                while save_idx <= length(save_grid) && save_grid[save_idx] <= t
                    tg = save_grid[save_idx]
                    push!(ts_out, tg); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
                    push!(Seff_out, total_s_eff(tg))
                    save_idx += 1
                end
            elseif rec_fired || t >= t1
                push!(ts_out, t); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
                push!(Seff_out, total_s_eff(t))
            end
            if hit_max_rec
                break
            end
        end
    end

    # R24-M6: On MaxIters early stop (especially with saveat), ensure final valid (t, state) is recorded
    if retcode === SciMLBase.ReturnCode.MaxIters
        if isempty(ts_out) || ts_out[end] < t
            push!(ts_out, t); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
            push!(Seff_out, total_s_eff(t))
        elseif ts_out[end] == t && (S_out[end] != n_S || I_out[end] != n_I || R_out[end] != n_R)
            S_out[end] = n_S; I_out[end] = n_I; R_out[end] = n_R; Seff_out[end] = total_s_eff(t)
        end
    end

    return WaningSellkeSolution(ts_out, S_out, I_out, R_out, Seff_out,
                                tot_inf, tot_reinf, inf_count, retcode, noise)
end

# SciMLBase.solve dispatch for SellkeProblem with `@susceptibility` kernel
function SciMLBase.solve(prob::SellkeProblem, alg::SellkeWaning;
                         saveat = nothing,
                         save_events = nothing,
                         save_transmission_tree = nothing,
                         maxevents = nothing,
                         noise::Union{Nothing, AbstractSellkeNoise} = nothing,
                         seed::Union{Nothing, Integer} = nothing,
                         replicate::Union{Nothing, Integer} = nothing,
                         kwargs...)
    if !isempty(kwargs)
        bad = join(string.(keys(kwargs)), ", ")
        throw(ArgumentError("Unknown keyword argument(s) for `SellkeWaning`: $bad."))
    end
    save_ev_eff = save_events !== nothing ? Bool(save_events) : Bool(get(prob.kwargs, :save_events, false))
    save_tt_eff = save_transmission_tree !== nothing ? Bool(save_transmission_tree) : Bool(get(prob.kwargs, :save_transmission_tree, false))
    if save_ev_eff || save_tt_eff
        throw(ArgumentError("`SellkeWaning` does not support `save_events = true` or `save_transmission_tree = true`."))
    end
    saveat_eff = saveat !== nothing ? saveat : get(prob.kwargs, :saveat, nothing)
    maxevents_eff = maxevents !== nothing ? Int(maxevents) : Int(get(prob.kwargs, :maxevents, alg.maxevents))
    p = _extract_single_sir_params(prob; allow_susceptibility_kernel = true,
                                   allow_infectivity_kernel = true,
                                   allow_latent_stages = false)
    ad = prob.report.structural.adapted
    meta = ad.system_metadata
    p_sym = Dict{Symbol, Float64}(ad.parameter_names[i] => prob.report.param_values[ad.parameters[i]]
                                  for i in eachindex(ad.parameters))

    # Locate compiled @susceptibility kernel and species-matched @infectivity kernel on metadata
    sus_kernels = SusceptibilityKernel[]
    inf_kernels = InfectivityKernel[]
    if meta !== nothing
        for (_, v) in meta.species_specs
            if v isa SusceptibilityKernel
                push!(sus_kernels, v)
            elseif v isa InfectivityKernel
                push!(inf_kernels, v)
            elseif v isa SpeciesSellkeSpec && v.infectivity_kernel !== nothing
                push!(inf_kernels, v.infectivity_kernel)
            end
        end
    end
    length(sus_kernels) == 1 ||
        throw(ArgumentError("`solve(prob, SellkeWaning())` requires exactly one `@susceptibility R(a) = ...` declaration on `@sellke_network`; found $(length(sus_kernels))."))
    sus_kernel = sus_kernels[1]
    inf_sp_name = ad.species_names[p.i_idx]
    inf_kernel = nothing
    for ik in inf_kernels
        if ik.species === inf_sp_name
            inf_kernel = ik
        else
            throw(ArgumentError("`solve(prob, SellkeWaning())` only supports an `@infectivity` kernel on the infectious compartment `:$inf_sp_name`; found `@infectivity` on `:$(ik.species)`."))
        end
    end

    sc = prob.report.structural
    auto_specs = compile_autonomous_exits(prob.report)
    r_idx = findfirst(==(sus_kernel.species), ad.species_names)
    r_idx !== nothing ||
        throw(ArgumentError("`@susceptibility` declared on unknown species `:$(sus_kernel.species)`; model species are $(ad.species_names)."))
    if r_idx in sc.driven || (haskey(auto_specs, r_idx) && _is_active_auto_spec(auto_specs[r_idx]))
        throw(ArgumentError("`@susceptibility` species `:$(sus_kernel.species)` must be the recovered (absorbing) compartment, not a driven or active infectious stage."))
    end
    if p.r_idx !== r_idx
        throw(ArgumentError("`solve(prob, SellkeWaning())` requires the infectious compartment `:$(ad.species_names[p.i_idx])` to recover into `@susceptibility` species `:$(sus_kernel.species)` (got `:$(p.r_idx === nothing ? :∅ : ad.species_names[p.r_idx])`)."))
    end
    R0_init = prob.u0[r_idx]

    w_fn = sus_kernel.bind_fn !== nothing ? sus_kernel.bind_fn(p_sym) : (a -> sus_kernel.kernel_fn(p_sym, a))
    w_curve = CallableWaning(w_fn)
    inf_fn = if inf_kernel !== nothing
        inf_kernel.bind_fn !== nothing ? inf_kernel.bind_fn(p_sym) : (a -> inf_kernel.kernel_fn(p_sym, a))
    else
        nothing
    end

    tape = if noise !== nothing
        noise
    elseif seed === nothing && replicate !== nothing
        next_replicate(prob.noise, replicate)
    elseif seed !== nothing || replicate !== nothing
        SellkeNoise(seed === nothing ? _noise_seed(prob.noise) : (seed % UInt64),
                    replicate === nothing ? _noise_replicate(prob.noise) : (replicate % UInt64))
    else
        prob.noise
    end

    # Scale β to the active SIR population N_sim = S0 + I0 + R0_init so FOI = β_sim * n_I / N_sim = h_at_I1 * n_I
    # remains exact even when extra absorbing compartments (e.g. vaccinated V) or counters are present.
    N_sim = p.S0 + p.I0 + R0_init
    β_sim = p.h_at_I1 * Float64(max(1, N_sim))
    return simulate_waning(p.S0, p.I0, β_sim, p.dwell_dist, w_curve, prob.tspan;
                           R0_init = R0_init, dt_max = alg.dt_max, saveat = saveat_eff,
                           boost_factor = alg.boost_factor,
                           waning_rate_dist = alg.waning_rate_dist,
                           infectivity = inf_fn, noise = tape,
                           maxevents = maxevents_eff)
end

# ---------------------------------------------------------------------------
# Exact Endemic Equilibrium & Age-Structured PDE/Volterra FLLN (Forien et al. 2025)
# ---------------------------------------------------------------------------

"""
    waning_endemic_equilibrium(β::Real, dwell_dist::UnivariateDistribution,
                               waning_curve::AbstractWaningCurve;
                               a_max = 1000.0)

Exact endemic equilibrium of the Forien, Pang, Pardoux & Zotsa-Ngoufack (2025)
continuous waning immunity model: solves the exact scalar fixed-point equation

`λ* = β * E[τ] / (E[τ] + ∫_0^∞ exp(-λ* ∫_0^a σ(u) du) da)`

for the endemic force of infection `λ*` and endemic prevalence `I* = λ* / β`.
Returns `(R0, R0_reinf, endemic, I_star, R_star, lambda_star, mean_wait_R, S_eff_star)`.
"""
function waning_endemic_equilibrium(β::Real, dwell_dist::UnivariateDistribution,
                                    waning_curve::AbstractWaningCurve;
                                    a_max::Real = 1000.0)
    βf = Float64(β)
    (isfinite(βf) && βf >= 0.0) || throw(ArgumentError("β must be finite and >= 0."))
    μ_τ = _dist_mean_safe(dwell_dist)
    (isfinite(μ_τ) && μ_τ > 0.0) || throw(ArgumentError("dwell_dist must have finite positive mean."))
    R0 = βf * μ_τ
    σ_inf = _waning_asymptotic_sus(waning_curve; scale_ref = max(μ_τ, Float64(a_max)))
    R0_reinf = R0 * σ_inf
    if R0_reinf <= 1.0 + 1e-12
        return (R0 = R0, R0_reinf = R0_reinf, endemic = false,
                I_star = 0.0, R_star = 0.0, lambda_star = 0.0,
                mean_wait_R = Inf, S_eff_star = σ_inf)
    end

    # Compute T_R(λ) = ∫_0^∞ exp(-λ Σ(a)) da with time-unit-invariant adaptive window scaling
    function mean_wait_R(λ::Float64)::Float64
        λ <= 0.0 && return Inf
        # Analytic exact integral over known zero-susceptibility refractory interval [0, d]
        a_start = waning_curve isa DelayedExponentialWaning ? max(0.0, waning_curve.delay) : 0.0
        base_wait = a_start
        # Choose active integration window [a_start, a_start + win] dynamically in the problem's own time units
        # so λ * Σ(a_start + win) ≈ 40 regardless of whether rates are 1e-6 or 1e6.
        w_scale = if waning_curve isa ExponentialWaning
            waning_curve.ω > 0.0 ? inv(waning_curve.ω) : 0.0
        elseif waning_curve isa DelayedExponentialWaning
            (waning_curve.ω > 0.0 ? inv(waning_curve.ω) : 0.0) + max(0.0, waning_curve.delay)
        elseif waning_curve isa HillWaning
            waning_curve.a50
        else
            0.0
        end
        s_ref = 1.0 / max(λ * max(σ_inf, 1e-12), 1e-300)
        win_cap = min(1e290, max(1e12, 1e12 * μ_τ, 1e12 * s_ref, 1e12 * w_scale, Float64(a_max)))
        win = min(win_cap, max(40.0 * s_ref, w_scale, 1e-300))
        if !(isfinite(win) && win > 0.0)
            win = max(1.0, μ_τ)
        end
        win_floor = max(1e-15 * s_ref, floatmin(Float64))
        win_lo = 0.0
        win_hi = Inf
        for _ in 1:200
            val_int = λ * _waning_interval_integral(waning_curve, a_start, a_start + win)
            if val_int < 35.0 && win < win_cap
                win_lo = win
                win = isfinite(win_hi) ? 0.5 * (win_lo + win_hi) : min(win_cap, win * 2.0)
            elseif val_int > 120.0 && win > win_floor
                win_hi = win
                win = win_lo > 0.0 ? 0.5 * (win_lo + win_hi) : max(win_floor, win * 0.5)
            else
                break
            end
            if win_lo > 0.0 && isfinite(win_hi) && (win_hi - win_lo) <= 1e-12 * max(win_hi, floatmin(Float64))
                break
            end
        end
        A_cut = a_start + win
        n_sub = 400
        acc = base_wait
        Σ_prev = 0.0
        a_prev = a_start
        len_win = A_cut - a_start
        for k in 1:n_sub
            u = k / n_sub
            a_cur = a_start + len_win * u * u
            Σ_cur = Σ_prev + _waning_interval_integral(waning_curve, a_prev, a_cur)
            a_mid = _safe_midpoint(a_prev, a_cur)
            Σ_mid = Σ_prev + _waning_interval_integral(waning_curve, a_prev, a_mid)
            acc += (a_cur - a_prev) / 6.0 * (exp(-λ * Σ_prev) + 4.0 * exp(-λ * Σ_mid) + exp(-λ * Σ_cur))
            a_prev = a_cur
            Σ_prev = Σ_cur
        end
        # Analytic exponential tail beyond A_cut assuming σ(a) ≈ σ(A_cut)
        σ_tail = max(waning_curve(A_cut), 0.0)
        if σ_tail > 0.0 && λ * Σ_prev < 700.0
            acc += exp(-λ * Σ_prev) / (λ * σ_tail)
        end
        return acc
    end

    # Fixed point f(λ) = β * μ_τ / (μ_τ + T_R(λ)) - λ = 0 on (0, β)
    # Solve the cancellation-free log-residual g(u) = (log(β) - u) - log(1 + T_R(exp(u)) / μ_τ) = 0
    # directly in u = log(λ) so ultra-slow waning (λ* ~ 1e-200) achieves full precision and g(log(β)) <= 0 always holds.
    log_β = log(βf)
    @inline function log_res_u(u::Float64)::Float64
        tr = mean_wait_R(exp(u))
        isfinite(tr) || return -Inf
        log_den_ratio = tr <= μ_τ ? log1p(tr / μ_τ) : (log(tr) - log(μ_τ) + log1p(μ_τ / tr))
        return (log_β - u) - log_den_ratio
    end
    u_hi = log_β
    lo = 1e-9 * βf
    u_lo = log(lo)
    while lo > 1e-300 && log_res_u(u_lo) <= 0.0
        u_hi = u_lo
        lo *= 0.1
        u_lo = log(lo)
    end
    log_res_u(u_lo) > 0.0 || throw(ErrorException("waning_endemic_equilibrium: failed to bracket positive endemic root (R0_reinf=$R0_reinf)."))
    u_star = Roots.find_zero(log_res_u, (u_lo, u_hi), Roots.Brent())
    λ_star = min(exp(u_star), βf)
    T_R = mean_wait_R(λ_star)
    I_star = min(1.0, λ_star / βf)
    return (R0 = R0, R0_reinf = R0_reinf, endemic = true,
            I_star = I_star, R_star = 1.0 - I_star,
            lambda_star = λ_star, mean_wait_R = T_R,
            S_eff_star = 1.0 / R0)
end

"""
    waning_flln(β::Real, dwell_dist::UnivariateDistribution,
                waning_curve::AbstractWaningCurve,
                tspan::Tuple{Real, Real};
                S0 = 0.99, I0 = 0.01, R0_init = 0.0,
                dt = 0.1, a_max = nothing)

Exact deterministic functional law of large numbers (FLLN) age-structured PDE/Volterra
trajectory for continuous waning immunity (Forien, Pang, Pardoux & Zotsa-Ngoufack 2025):
- Tracks naive susceptibles `S_naive(t)`, non-Markovian infectious prevalence `I(t)`
  via exact renewal survival kernel `F̄_τ`, and recovered age-density `r(t, a)` advected
  along characteristics `da/dt = 1` with hazard `σ(a) * λ_FOI(t)`.
- Conserves total population mass `S_naive(t) + I(t) + R_waning(t) == S0 + I0 + R0_init`.

Returns `(t, S_naive, I, R_waning, S_eff, incidence, foi)`.
"""
function waning_flln(β::Real, dwell_dist::UnivariateDistribution,
                     waning_curve::AbstractWaningCurve,
                     tspan::Tuple{Real, Real};
                     S0::Real = 0.99, I0::Real = 0.01, R0_init::Real = 0.0,
                     dt::Real = 0.1, a_max::Union{Nothing, Real} = nothing)
    βf = Float64(β)
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    dtf = Float64(dt)
    s0f, i0f, r0f = Float64(S0), Float64(I0), Float64(R0_init)
    (isfinite(βf) && βf >= 0.0 && isfinite(t0) && isfinite(t1) && t1 >= t0 && dtf > 0.0) ||
        throw(ArgumentError("Invalid β, tspan, or dt."))
    (isfinite(s0f) && isfinite(i0f) && isfinite(r0f) && s0f >= 0.0 && i0f >= 0.0 && r0f >= 0.0) ||
        throw(ArgumentError("Initial compartments S0, I0, R0_init must be finite and >= 0."))
    N_tot = s0f + i0f + r0f
    N_tot > 0.0 || throw(ArgumentError("Total population S0 + I0 + R0_init must be > 0."))

    if t1 == t0
        s0_tau = (dwell_dist isa Dirac && Float64(dwell_dist.value) == 0.0) ? 0.0 :
                 clamp(_safe_ccdf(dwell_dist, 0.0), 0.0, 1.0)
        i_at0 = i0f * s0_tau
        r_at0 = r0f + i0f * (1.0 - s0_tau)
        seff0 = s0f + r_at0 * waning_curve(0.0)
        return (t = Float64[t0], S_naive = Float64[s0f], I = Float64[i_at0],
                R_waning = Float64[r_at0], S_eff = Float64[seff0],
                incidence = Float64[0.0], foi = Float64[βf * (i_at0 / N_tot)])
    end

    n_steps = max(1, ceil(Int, (t1 - t0) / dtf))
    h = (t1 - t0) / n_steps
    ts = collect(Float64, range(t0, t1; length = n_steps + 1))
    a_grid = collect(Float64, range(0.0, t1 - t0; length = n_steps + 1))
    a_mid = [_safe_midpoint(a_grid[d], a_grid[d + 1]) for d in 1:n_steps]

    amax_f = if a_max === nothing
        t1 - t0 + 2h
    else
        af = Float64(a_max)
        (isfinite(af) && af > 0.0) || throw(ArgumentError("a_max must be finite and > 0; got $a_max."))
        af
    end
    n_age = max(2, min(n_steps + 2, ceil(Int, min(amax_f, (n_steps + 2) * h) / h)))
    # Exact per-bin waning integrals ∫_{a_{k-1}}^{a_k} σ(a) da for k = 1..n_age (exact even for StepWaning!)
    @inline age_edge(k::Int) = k <= n_steps ? a_grid[k + 1] : Float64(k) * h
    σ_int = [_waning_interval_integral(waning_curve, age_edge(k - 1), age_edge(k)) for k in 1:n_age]
    σ_tail = _waning_asymptotic_sus(waning_curve; scale_ref = max(amax_f, t1 - t0))

    # Precompute dwell survival kernel on the exact TwicePrecision age grid:
    # - Initial cohort I0 has exact age a_grid[d+1] at step d: S_init[d+1] = F̄_τ(a_grid[d+1])
    # - Newly infected cohorts entering during step j have midpoint age a_mid[d] after d = n - j + 1 steps
    @inline function surv_τ(a::Float64)::Float64
        a < 0.0 && return 1.0
        return _safe_ccdf(dwell_dist, a)
    end
    # R24-M21: Cancellation-free interval recovery probabilities
    S_init = [surv_τ(a_grid[d + 1]) for d in 0:n_steps]
    p_rec_init = [_dist_interval_mass(dwell_dist, a_grid[d], a_grid[d + 1], S_init[d], S_init[d + 1]) for d in 1:n_steps]
    S_mid = [surv_τ(a_mid[d]) for d in 1:n_steps]
    p_rec_mid = Vector{Float64}(undef, n_steps)
    p_rec_mid[1] = clamp(exp(_safe_logcdf(dwell_dist, a_mid[1])), 0.0, 1.0)
    for d in 2:n_steps
        p_rec_mid[d] = _dist_interval_mass(dwell_dist, a_mid[d - 1], a_mid[d], S_mid[d - 1], S_mid[d])
    end

    # Track initial R0 (plus instant-0 recoveries) separately at EXACT age n*h instead of midpoint bin (n+0.5)*h
    r_init_cur = r0f + i0f * (1.0 - S_init[1])
    r_bins = zeros(Float64, n_age)
    r_next = zeros(Float64, n_age)

    S_vec = Vector{Float64}(undef, n_steps + 1)
    I_vec = Vector{Float64}(undef, n_steps + 1)
    R_vec = Vector{Float64}(undef, n_steps + 1)
    Seff_vec = Vector{Float64}(undef, n_steps + 1)
    inc_vec = zeros(Float64, n_steps + 1)
    foi_vec = Vector{Float64}(undef, n_steps + 1)

    dC = zeros(Float64, n_steps)  # new infections in interval n

    S_cur = s0f
    I_cur = i0f * S_init[1]
    R_cur = r_init_cur
    S_vec[1] = S_cur
    I_vec[1] = I_cur
    R_vec[1] = R_cur
    Seff_vec[1] = S_cur + r_init_cur * waning_curve(0.0)
    foi_vec[1] = βf * (I_cur / N_tot)

    for n in 1:n_steps
        λ_n = βf * (I_cur / N_tot)
        # New infections in step n from naive S and waning R bins (exact exponential depletion per bin)
        surv_S = exp(-λ_n * h)
        inf_S = S_cur * (-expm1(-λ_n * h))
        S_new = S_cur * surv_S

        inf_R = 0.0
        if r_init_cur > 0.0
            # R24-M4 & R24-M22: Use exact TwicePrecision age_edge and multiplicative survival exp(-rate)
            rate_init = λ_n * _waning_interval_integral(waning_curve, age_edge(n - 1), age_edge(n))
            inf_init = r_init_cur * (-expm1(-rate_init))
            inf_R += inf_init
            r_init_cur *= exp(-rate_init)
        end
        fill!(r_next, 0.0)
        @inbounds for k in 1:(n_age - 1)
            rk = r_bins[k]
            rk == 0.0 && continue
            rate_k = σ_int[k] * λ_n
            inf_k = rk * (-expm1(-rate_k))
            inf_R += inf_k
            r_next[k + 1] += rk * exp(-rate_k)
        end
        # Tail bin stays in n_age
        rt = r_bins[n_age]
        if rt > 0.0
            rate_t = σ_tail * λ_n * h
            inf_t = rt * (-expm1(-rate_t))
            inf_R += inf_t
            r_next[n_age] += rt * exp(-rate_t)
        end

        dC_n = inf_S + inf_R
        dC[n] = dC_n

        # Recoveries during step n from initial I0 and all previous infection cohorts dC[1..n]
        rec_n = i0f * p_rec_init[n]
        @inbounds for j in 1:n
            rec_n += dC[j] * p_rec_mid[n - j + 1]
        end
        r_next[1] += rec_n

        # Exact active prevalence I(t_n) matching midpoint survival S_mid
        I_new = i0f * S_init[n + 1]
        @inbounds for j in 1:n
            I_new += dC[j] * S_mid[n - j + 1]
        end

        S_cur = S_new
        I_cur = max(0.0, I_new)
        r_bins, r_next = r_next, r_bins
        R_cur = r_init_cur + sum(r_bins)

        seff = S_cur + r_init_cur * waning_curve(age_edge(n))
        @inbounds for k in 1:(n_age - 1)
            seff += r_bins[k] * waning_curve(age_edge(k - 1))
        end
        seff += r_bins[n_age] * σ_tail

        S_vec[n + 1] = S_cur
        I_vec[n + 1] = I_cur
        R_vec[n + 1] = R_cur
        Seff_vec[n + 1] = seff
        inc_vec[n + 1] = dC_n / h
        foi_vec[n + 1] = βf * (I_cur / N_tot)
    end

    return (t = ts, S_naive = S_vec, I = I_vec, R_waning = R_vec,
            S_eff = Seff_vec, incidence = inc_vec, foi = foi_vec)
end
