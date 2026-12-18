# ===========================================================================
# Continuous-Hazard Inversion & Hybrid PDMP/Renewal Engine (Milestone 3 / ADR-007)
# ===========================================================================
#
# M3a: ScheduledIntervention, @infectivity kernels, decoupled (xc, xd) ContinuousFlow,
#      CalendarTimeInversion (augmented-ODE reference) & AnalyticInversion.
# M3b: CHVInversion (Veltz 2015 count-law backend with mandatory horizon cutoff),
#      ThinningInversion (enforced candidate-point bound check), QuadratureInversion
#      (strictly xc-free, upgraded via ext/SellkeQuadGKExt.jl).

"""
    ScheduledIntervention(time::Real, updates;
                          carry_autonomous::Bool = false,
                          state_pulses::AbstractVector{StatePulse} = StatePulse[])

Scheduled piecewise-constant parameter intervention applying `updates` (e.g.,
`[:β => 0.15]`) and/or instantaneous `state_pulses` (e.g., `transfer_pop`, `pulse_pop`)
at exact calendar time `time`, preempting any pending driven crossing.
When `carry_autonomous = true`, active in-flight autonomous sojourns are rescaled
pathwise-monotonically via `carry_conditional_residual` (`CompetingClocks.jl`-style
quantile-carry) to match the updated autonomous dwell distributions.
"""
struct ScheduledIntervention
    time::Float64
    updates::Vector{Pair{Symbol, Float64}}
    carry_autonomous::Bool
    state_pulses::Vector{StatePulse}
end

ScheduledIntervention(t::Float64, ups::Vector{Pair{Symbol, Float64}}, carry::Bool) =
    ScheduledIntervention(t, ups, carry, StatePulse[])

function ScheduledIntervention(t::Real, updates::AbstractVector{<:Pair};
                               carry_autonomous::Bool = false,
                               state_pulses::AbstractVector{StatePulse} = StatePulse[])
    tv = Float64(t)
    isfinite(tv) || throw(ArgumentError("ScheduledIntervention time must be finite; got $t."))
    ups = Pair{Symbol, Float64}[Symbol(k) => Float64(v) for (k, v) in updates]
    return ScheduledIntervention(tv, ups, carry_autonomous, collect(StatePulse, state_pulses))
end

ScheduledIntervention(t::Real, u::Pair;
                      carry_autonomous::Bool = false,
                      state_pulses::AbstractVector{StatePulse} = StatePulse[]) =
    ScheduledIntervention(t, [u]; carry_autonomous = carry_autonomous, state_pulses = state_pulses)

"""
    ContinuousFlow(u0::AbstractVector{<:Real}, f!::Function;
                   jump_affect! = nothing,
                   hazard_multiplier = nothing)

Decoupled continuous ODE component `dx_c/dt = f!(dxc, xc, xd, t)` for `SellkeHybrid`
(independent of `PiecewiseDeterministicMarkovProcesses.jl`, ADR-007).
- `u0`: initial continuous state vector `xc(t0)`
- `f!(dxc, xc, xd, t)`: in-place continuous RHS
- `jump_affect!(xc, xd, rx_idx, t)`: optional discrete-jump update to `xc`
- `hazard_multiplier(xc, xd, g_id, t) -> Float64`: optional multiplicative factor on
  driven group `g_id`'s per-capita hazard (default `1.0`)
"""
struct ContinuousFlow{F, J, H}
    u0::Vector{Float64}
    f!::F
    jump_affect!::J
    hazard_multiplier::H
end

function ContinuousFlow(u0::AbstractVector{<:Real}, f!;
                        jump_affect! = nothing,
                        hazard_multiplier = nothing)
    return ContinuousFlow(Float64.(u0), f!, jump_affect!, hazard_multiplier)
end

# ---------------------------------------------------------------------------
# Continuous-Hazard Inversion Backends (AbstractHazardInversion — ADR-007)
# ---------------------------------------------------------------------------

"""
    AbstractHazardInversion

Abstract supertype for continuous-hazard inversion backends used by `SellkeHybrid`.
"""
abstract type AbstractHazardInversion end

"""
    CalendarTimeInversion(; ode_alg = nothing, abstol = 1e-9, reltol = 1e-7)

M3a reference inverter integrating the augmented calendar-time ODE
`dxc/dt = F(xc, xd, t)`, `dΛ_g/dt = h_g(xc, xd, t)`, `dA_e/dt = r_e(xc, xd, t)`
with cubic Hermite dense event localization. Handles zero-rate plateaus natively
and preserves per-group `:coupled`, `:labelled`, and `:counts` contracts (ADR-007).
"""
struct CalendarTimeInversion{A} <: AbstractHazardInversion
    ode_alg::A
    abstol::Float64
    reltol::Float64
end

CalendarTimeInversion(; ode_alg = nothing, abstol::Float64 = 1e-9, reltol::Float64 = 1e-7) =
    CalendarTimeInversion(ode_alg, abstol, reltol)

"""
    AnalyticInversion(cum_hazard_fn, inv_cum_hazard_fn = nothing; abstol = 1e-12, reltol = 1e-10)

M3a exact inversion for verified closed-form cumulative hazard integrals
`Λ_inc = cum_hazard_fn(xd, g_id, t_start, t_end)`. Uses `inv_cum_hazard_fn(xd, g_id, t_start, Δ)`
if provided, otherwise inverts via `Roots.AlefeldPotraShi()` on `[t_start, t_limit]`.
"""
struct AnalyticInversion{C, I} <: AbstractHazardInversion
    cum_hazard_fn::C
    inv_cum_hazard_fn::I
    abstol::Float64
    reltol::Float64
end

AnalyticInversion(cum_hazard_fn, inv_cum_hazard_fn = nothing;
                  abstol::Float64 = 1e-12, reltol::Float64 = 1e-10) =
    AnalyticInversion(cum_hazard_fn, inv_cum_hazard_fn, abstol, reltol)

"""
    CHVInversion(ode_alg = nothing; phantom_rate = 0.0, abstol = 1e-9, reltol = 1e-7)

M3b Veltz (2015) Change-of-Variable ODE inverter: integrates `dt/ds = 1/λ_tot`,
`dxc/ds = F/λ_tot` over total hazard budget `s ∈ [0, Δ]` with mandatory calendar-time
horizon cutoff when `phantom_rate > 0` (ADR-007).
Strictly a **count-law** backend (rejects `equivalence === :coupled`).
"""
struct CHVInversion{A} <: AbstractHazardInversion
    ode_alg::A
    phantom_rate::Float64
    abstol::Float64
    reltol::Float64
    function CHVInversion(ode_alg = nothing; phantom_rate::Real = 0.0,
                          abstol::Float64 = 1e-9, reltol::Float64 = 1e-7)
        pr = Float64(phantom_rate)
        (isfinite(pr) && pr >= 0.0) ||
            throw(ArgumentError("CHVInversion requires finite phantom_rate >= 0; got $phantom_rate."))
        return new{typeof(ode_alg)}(ode_alg, pr, abstol, reltol)
    end
end

"""
    ThinningInversion(upper_bound; window = Inf)

M3b Lewis–Shedler thinning (rejection) inverter refreshing upper bound
`λ_bar = upper_bound(xc, xd, t_start, t_end)` across windows of length `window`.
Fails immediately with `DomainError` if an evaluated candidate point violates
`λ(t_cand) > λ_bar` (ADR-007).
"""
struct ThinningInversion{B, A} <: AbstractHazardInversion
    upper_bound::B
    window::Float64
    ode_alg::A
    abstol::Float64
    reltol::Float64
    function ThinningInversion(upper_bound; window::Real = Inf,
                               ode_alg = nothing,
                               abstol::Float64 = 1e-9, reltol::Float64 = 1e-7)
        w = Float64(window)
        w > 0.0 || throw(ArgumentError("ThinningInversion window must be > 0; got $window."))
        return new{typeof(upper_bound), typeof(ode_alg)}(upper_bound, w, ode_alg, abstol, reltol)
    end
end

"""
    QuadratureInversion(; abstol = 1e-10, reltol = 1e-8, breakpoints = Float64[])

M3b adaptive quadrature + `Roots.find_zero` inverter restricted strictly to
`xc`-free continuous-time hazards `λ(xd, t)` (ADR-007). Automatically upgrades to
`QuadGK.quadgk` when `QuadGK` is loaded (`ext/SellkeQuadGKExt.jl`).
"""
struct QuadratureInversion <: AbstractHazardInversion
    abstol::Float64
    reltol::Float64
    breakpoints::Vector{Float64}
end

QuadratureInversion(; abstol::Float64 = 1e-10, reltol::Float64 = 1e-8,
                    breakpoints::AbstractVector{<:Real} = Float64[]) =
    QuadratureInversion(abstol, reltol, sort!(Float64.(breakpoints)))

"""
    SellkeHybrid(inversion = CalendarTimeInversion();
                 continuous_flow = nothing,
                 interventions = ScheduledIntervention[])

Continuous-hazard / PDMP / Kermack–McKendrick renewal Sellke engine (Milestone 3 / ADR-007).
"""
struct SellkeHybrid{I <: AbstractHazardInversion, CF} <: AbstractSellkeAlgorithm
    inversion::I
    continuous_flow::CF
    interventions::Vector{ScheduledIntervention}
    force_per_agent::Bool
end

SellkeHybrid(inv::I, cf::CF, ivs::Vector{ScheduledIntervention}) where {I<:AbstractHazardInversion, CF} =
    SellkeHybrid{I, CF}(inv, cf, sort(ivs; by = iv -> iv.time), false)

function SellkeHybrid(inversion::AbstractHazardInversion = CalendarTimeInversion();
                      continuous_flow = nothing,
                      interventions::AbstractVector{ScheduledIntervention} = ScheduledIntervention[],
                      force_per_agent::Bool = false)
    ivs = sort(collect(interventions); by = iv -> iv.time)
    return SellkeHybrid(inversion, continuous_flow, ivs, force_per_agent)
end

const SellkeRenewal = SellkeHybrid

"""
    HybridMetadata

Diagnostics recorded on a `SellkeSolution` produced by `SellkeHybrid` (ADR-007).
"""
struct HybridMetadata
    inverter::Symbol
    abstol::Float64
    reltol::Float64
    n_null_jumps::Int
    n_interventions::Int
    xc_t::Vector{Float64}
    xc::Vector{Vector{Float64}}
end

# ---------------------------------------------------------------------------
# Extension hooks (specialized by ext/SellkeQuadGKExt.jl & ext/SellkeOrdinaryDiffEqExt.jl)
# ---------------------------------------------------------------------------

# Extension hook for QuadGK (set in SellkeQuadGKExt.__init__ — zero method overwriting!)
const _QUAD_BACKEND = Ref{Any}(nothing)

# Default built-in adaptive quadrature fallback (upgraded by SellkeQuadGKExt when QuadGK is loaded)
function _sellke_quadrature(f, a::Float64, b::Float64;
                            abstol::Float64 = 1e-10, reltol::Float64 = 1e-8)::Float64
    b <= a && return 0.0
    qfn = _QUAD_BACKEND[]
    if qfn !== nothing
        return Float64(qfn(f, a, b, abstol, reltol))
    end
    function gl_interval(lo::Float64, hi::Float64)
        span = hi - lo
        acc = 0.0
        @inbounds for i in eachindex(_GL32_NODES)
            acc += _GL32_WEIGHTS[i] * f(lo + span * _GL32_NODES[i])
        end
        return acc * span
    end
    function adapt(lo::Float64, hi::Float64, whole::Float64, depth::Int)::Float64
        mid = 0.5 * (lo + hi)
        left = gl_interval(lo, mid)
        right = gl_interval(mid, hi)
        est = left + right
        if depth <= 0 || abs(est - whole) <= max(abstol, reltol * abs(est))
            return est
        end
        return adapt(lo, mid, left, depth - 1) + adapt(mid, hi, right, depth - 1)
    end
    whole = gl_interval(a, b)
    return adapt(a, b, whole, 10)
end

# Extension hook for OrdinaryDiffEq ODE integration (nothing uses built-in DOPRI5)
_default_ode_alg(::Any) = nothing

function _integrate_ode_step(rhs!, y0::Vector{Float64}, t0::Float64, t1::Float64,
                             ::Nothing, abstol::Float64, reltol::Float64;
                             stop_cond = nothing)
    return _dopri5_integrate(rhs!, y0, t0, t1, abstol, reltol; stop_cond = stop_cond)
end

function _integrate_ode_step(rhs!, y0::Vector{Float64}, t0::Float64, t1::Float64,
                             ode_alg, abstol::Float64, reltol::Float64;
                             stop_cond = nothing)
    throw(ArgumentError("Unsupported `ode_alg` of type `$(typeof(ode_alg))`. Pass `ode_alg = nothing` for the built-in DOPRI5 integrator, or load `OrdinaryDiffEq` (`using OrdinaryDiffEq`) to use SciML ODE algorithms."))
end

# ---------------------------------------------------------------------------
# Built-in zero-dependency adaptive Dormand–Prince RK5(4)7M with cubic Hermite
# dense event localization & reusable workspace (works without OrdinaryDiffEq!)
# ---------------------------------------------------------------------------

struct _DOPRI5Workspace
    y::Vector{Float64}
    k1::Vector{Float64}
    k2::Vector{Float64}
    k3::Vector{Float64}
    k4::Vector{Float64}
    k5::Vector{Float64}
    k6::Vector{Float64}
    k7::Vector{Float64}
    ytmp::Vector{Float64}
    ynew::Vector{Float64}
    yinterp::Vector{Float64}
end

function _DOPRI5Workspace(n::Int)
    return _DOPRI5Workspace(
        Vector{Float64}(undef, n), Vector{Float64}(undef, n), Vector{Float64}(undef, n),
        Vector{Float64}(undef, n), Vector{Float64}(undef, n), Vector{Float64}(undef, n),
        Vector{Float64}(undef, n), Vector{Float64}(undef, n), Vector{Float64}(undef, n),
        Vector{Float64}(undef, n), Vector{Float64}(undef, n)
    )
end

@inline function _integrate_ode_step!(ws::_DOPRI5Workspace, rhs!::FR, y0::Vector{Float64},
                                      t0::Float64, t1::Float64,
                                      ::Nothing, abstol::Float64, reltol::Float64;
                                      stop_cond::FS = nothing) where {FR, FS}
    return _dopri5_integrate!(ws, rhs!, y0, t0, t1, abstol, reltol; stop_cond = stop_cond)
end

function _integrate_ode_step!(ws::_DOPRI5Workspace, rhs!::FR, y0::Vector{Float64},
                              t0::Float64, t1::Float64,
                              ode_alg, abstol::Float64, reltol::Float64;
                              stop_cond::FS = nothing) where {FR, FS}
    return _integrate_ode_step(rhs!, y0, t0, t1, ode_alg, abstol, reltol; stop_cond = stop_cond)
end

@inline function _dopri5_trial_step!(ynew::Vector{Float64},
                                     k2::Vector{Float64}, k3::Vector{Float64}, k4::Vector{Float64},
                                     k5::Vector{Float64}, k6::Vector{Float64}, k7::Vector{Float64},
                                     ytmp::Vector{Float64}, rhs!::FR,
                                     y::Vector{Float64}, k1::Vector{Float64},
                                     t::Float64, h::Float64) where {FR}
    n = length(y)
    @inbounds for i in 1:n
        ytmp[i] = y[i] + h * (1/5) * k1[i]
    end
    rhs!(k2, ytmp, t + h * (1/5))

    @inbounds for i in 1:n
        ytmp[i] = y[i] + h * ((3/40) * k1[i] + (9/40) * k2[i])
    end
    rhs!(k3, ytmp, t + h * (3/10))

    @inbounds for i in 1:n
        ytmp[i] = y[i] + h * ((44/45) * k1[i] - (56/15) * k2[i] + (32/9) * k3[i])
    end
    rhs!(k4, ytmp, t + h * (4/5))

    @inbounds for i in 1:n
        ytmp[i] = y[i] + h * ((19372/6561) * k1[i] - (25360/2187) * k2[i] +
                              (64448/6561) * k3[i] - (212/729) * k4[i])
    end
    rhs!(k5, ytmp, t + h * (8/9))

    @inbounds for i in 1:n
        ytmp[i] = y[i] + h * ((9017/3168) * k1[i] - (355/33) * k2[i] +
                              (46732/5247) * k3[i] + (49/176) * k4[i] - (5103/18656) * k5[i])
    end
    rhs!(k6, ytmp, t + h)

    @inbounds for i in 1:n
        ynew[i] = y[i] + h * ((35/384) * k1[i] + (500/1113) * k3[i] +
                              (125/192) * k4[i] - (2187/6784) * k5[i] + (11/84) * k6[i])
    end
    rhs!(k7, ynew, t + h)
    return ynew
end

function _dopri5_integrate!(ws::_DOPRI5Workspace, rhs!::FR, y0::Vector{Float64},
                            t0::Float64, t1::Float64,
                            abstol::Float64, reltol::Float64;
                            stop_cond::FS = nothing) where {FR, FS}
    n = length(y0)
    y = ws.y
    copyto!(y, 1, y0, 1, n)
    t = t0
    t1 <= t0 && return (t = t0, y = y, hit = false, status = :endpoint)

    k1 = ws.k1
    k2 = ws.k2
    k3 = ws.k3
    k4 = ws.k4
    k5 = ws.k5
    k6 = ws.k6
    k7 = ws.k7
    ytmp = ws.ytmp
    ynew = ws.ynew
    yinterp = ws.yinterp

    rhs!(k1, y, t)
    h_max = min(t1 - t0, max(1e-6, 0.05 * (t1 - t0)))
    h = h_max
    max_steps = 200_000
    steps = 0
    inv_n = 1.0 / Float64(max(1, n))

    while t < t1 && steps < max_steps
        steps += 1
        if t + h > t1
            h = t1 - t
        end
        h <= 0.0 && break

        # DOPRI5 stages
        _dopri5_trial_step!(ynew, k2, k3, k4, k5, k6, k7, ytmp, rhs!, y, k1, t, h)

        # Embedded 4th-order error estimate
        err_norm = 0.0
        finite_ok = true
        @inbounds for i in 1:n
            yi = ynew[i]
            if !isfinite(yi)
                finite_ok = false
                break
            end
            e = h * ((71/57600) * k1[i] - (71/16695) * k3[i] + (71/1920) * k4[i] -
                     (17253/339200) * k5[i] + (22/525) * k6[i] - (1/40) * k7[i])
            sc = abstol + reltol * max(abs(y[i]), abs(yi))
            r = e / sc
            err_norm += r * r
        end
        h_floor = max(16.0 * eps(max(abs(t), abs(t1))), floatmin(Float64))
        if !finite_ok || !isfinite(err_norm)
            if h <= h_floor
                return (t = t, y = y, hit = false, status = :failed)
            end
            h *= 0.25
            continue
        end
        err_norm = sqrt(err_norm * inv_n)

        if err_norm <= 1.0 || h <= h_floor
            # Step accepted — check stopping condition on [t, t + h]
            if FS !== Nothing
                g0 = stop_cond(y, t)
                g1 = stop_cond(ynew, t + h)
                if isnan(g0) || isnan(g1)
                    return (t = t, y = y, hit = false, status = :failed)
                end
                if g0 <= 0.0 && g1 >= 0.0
                    if g0 == 0.0
                        return (t = t, y = y, hit = true, status = :hit)
                    elseif g1 == 0.0
                        copyto!(y, 1, ynew, 1, n)
                        return (t = t + h, y = y, hit = true, status = :hit)
                    end
                    # Initial guess via zero-allocation cubic Hermite bisection on θ ∈ [0, 1]
                    hlo = 0.0
                    hhi = 1.0
                    @inbounds for _ in 1:20
                        θm = 0.5 * (hlo + hhi)
                        om = 1.0 - θm
                        om2 = om * om
                        θ2 = θm * θm
                        h00 = (1.0 + 2.0 * θm) * om2
                        h10 = θm * om2 * h
                        h01 = θ2 * (3.0 - 2.0 * θm)
                        h11 = θ2 * (θm - 1.0) * h
                        for i in 1:n
                            yinterp[i] = h00 * y[i] + h10 * k1[i] + h01 * ynew[i] + h11 * k7[i]
                        end
                        if stop_cond(yinterp, t + θm * h) <= 0.0
                            hlo = θm
                        else
                            hhi = θm
                        end
                    end
                    θ_cur = clamp(0.5 * (hlo + hhi), 1e-12, 1.0 - 1e-12)
                    # Safeguarded secant/bisection refinement using 5th-order DOPRI5 substeps
                    # respecting abstol cleanly without a 1.0 floor.
                    lo, hi = 0.0, 1.0
                    glo, ghi = g0, g1
                    tol_g = min(abstol * 1e-4, 1e-12 * max(abs(g1 - g0), abstol))
                    tol_t = max(16.0 * eps(max(abs(t), abs(t + h))), 1e-14 * h)
                    for _ in 1:35
                        _dopri5_trial_step!(yinterp, k2, k3, k4, k5, k6, k7, ytmp, rhs!, y, k1, t, θ_cur * h)
                        gm = stop_cond(yinterp, t + θ_cur * h)
                        if abs(gm) <= tol_g || (hi - lo) * h <= tol_t
                            if gm < -tol_g
                                θ_cur = hi
                                _dopri5_trial_step!(yinterp, k2, k3, k4, k5, k6, k7, ytmp, rhs!, y, k1, t, θ_cur * h)
                            end
                            copyto!(y, 1, yinterp, 1, n)
                            return (t = t + θ_cur * h, y = y, hit = true, status = :hit)
                        end
                        if gm < 0.0
                            lo, glo = θ_cur, gm
                        else
                            hi, ghi = θ_cur, gm
                        end
                        denom = ghi - glo
                        θ_next = (isfinite(denom) && denom != 0.0) ? lo - glo * (hi - lo) / denom : 0.5 * (lo + hi)
                        margin = 0.02 * (hi - lo)
                        if !(lo + margin < θ_next < hi - margin)
                            θ_next = 0.5 * (lo + hi)
                        end
                        θ_cur = θ_next
                    end
                    _dopri5_trial_step!(yinterp, k2, k3, k4, k5, k6, k7, ytmp, rhs!, y, k1, t, θ_cur * h)
                    if stop_cond(yinterp, t + θ_cur * h) < -tol_g
                        θ_cur = hi
                        _dopri5_trial_step!(yinterp, k2, k3, k4, k5, k6, k7, ytmp, rhs!, y, k1, t, θ_cur * h)
                    end
                    copyto!(y, 1, yinterp, 1, n)
                    return (t = t + θ_cur * h, y = y, hit = true, status = :hit)
                end
            end

            t += h
            copyto!(y, 1, ynew, 1, n)
            copyto!(k1, 1, k7, 1, n)
            fac = err_norm == 0.0 ? 5.0 : min(5.0, max(0.2, 0.9 * err_norm^(-0.2)))
            h = min(h_max, h * fac)
        else
            fac = max(0.1, 0.9 * err_norm^(-0.25))
            h *= fac
        end
    end

    tol_end = min(0.01 * max(0.0, t1 - t0), max(16.0 * eps(max(abs(t0), abs(t1))), 1e-12 * max(abs(t0), abs(t1), t1 - t0)))
    if t < t1 - tol_end
        return (t = t, y = y, hit = false, status = :failed)
    end
    return (t = t, y = y, hit = false, status = :endpoint)
end

function _dopri5_integrate(rhs!, y0::Vector{Float64}, t0::Float64, t1::Float64,
                           abstol::Float64, reltol::Float64;
                           stop_cond = nothing)
    ws = _DOPRI5Workspace(length(y0))
    return _dopri5_integrate!(ws, rhs!, y0, t0, t1, abstol, reltol; stop_cond = stop_cond)
end

# ---------------------------------------------------------------------------
# Compile declarative @flow (FlowSpec) into ContinuousFlow + mutable p_sym
# ---------------------------------------------------------------------------

@inline _eval_flow_rhs_step!(dxc, ::Int, xc, xd, p_vec, t, ::Tuple{}, ::Tuple{}, ::Tuple{}) = nothing
@inline function _eval_flow_rhs_step!(dxc, i::Int, xc, xd, p_vec, t,
                                      fns::Tuple, sp_idxs::Tuple, p_idxs::Tuple)
    @inbounds dxc[i] = first(fns)(xc, xd, first(sp_idxs), p_vec, first(p_idxs), t)
    return _eval_flow_rhs_step!(dxc, i + 1, xc, xd, p_vec, t,
                                Base.tail(fns), Base.tail(sp_idxs), Base.tail(p_idxs))
end

struct _FlowRHS{RF, SI, PI}
    rhs_fns::RF
    rhs_sp_idxs::SI
    rhs_p_idxs::PI
    p_vec::Vector{Float64}
end

function (f::_FlowRHS{RF, SI, PI})(dxc, xc, xd, t) where {RF <: Tuple, SI <: Tuple, PI <: Tuple}
    _eval_flow_rhs_step!(dxc, 1, xc, xd, f.p_vec, t, f.rhs_fns, f.rhs_sp_idxs, f.rhs_p_idxs)
    return nothing
end

function (f::_FlowRHS)(dxc, xc, xd, t)
    rhs_fns = f.rhs_fns
    rhs_sp = f.rhs_sp_idxs
    rhs_p = f.rhs_p_idxs
    p_vec = f.p_vec
    @inbounds for i in eachindex(rhs_fns)
        dxc[i] = rhs_fns[i](xc, xd, rhs_sp[i], p_vec, rhs_p[i], t)
    end
    return nothing
end

@inline _eval_flow_mult_step(g_id::Int, ::Int, xc, xd, p_vec, t, ::Tuple{}, ::Tuple{}, ::Tuple{}) = one(eltype(xc))
@inline function _eval_flow_mult_step(g_id::Int, i::Int, xc, xd, p_vec, t,
                                      fns::Tuple, sp_idxs::Tuple, p_idxs::Tuple)
    if i == g_id
        fn = first(fns)
        fn === nothing && return one(eltype(xc))
        return fn(xc, xd, first(sp_idxs), p_vec, first(p_idxs), t)
    end
    return _eval_flow_mult_step(g_id, i + 1, xc, xd, p_vec, t,
                                Base.tail(fns), Base.tail(sp_idxs), Base.tail(p_idxs))
end

struct _FlowHazardMult{MF, SI, PI}
    mult_fns::MF
    mult_sp_idxs::SI
    mult_p_idxs::PI
    p_vec::Vector{Float64}
    use_raw_xd::BitVector
end

function (hm::_FlowHazardMult{MF, SI, PI})(xc, xd, g_id::Int, t) where {MF <: Tuple, SI <: Tuple, PI <: Tuple}
    return _eval_flow_mult_step(g_id, 1, xc, xd, hm.p_vec, t, hm.mult_fns, hm.mult_sp_idxs, hm.mult_p_idxs)
end

function (hm::_FlowHazardMult)(xc, xd, g_id::Int, t)
    fn = @inbounds hm.mult_fns[g_id]
    fn === nothing && return one(eltype(xc))
    return fn(xc, xd, @inbounds(hm.mult_sp_idxs[g_id]), hm.p_vec, @inbounds(hm.mult_p_idxs[g_id]), t)
end

function _compile_flow_spec(report::CompilationReport, exit_grouping::Symbol;
                            p_vec_override = nothing)
    adapted = report.structural.adapted
    meta = adapted.system_metadata
    fspec = meta === nothing ? nothing : meta.flow_spec
    fspec === nothing && return (nothing, nothing)

    p_vec = p_vec_override !== nothing ? p_vec_override :
            Float64[report.param_values[p] for p in adapted.parameters]
    p_sym = _param_symbol_dict(adapted, report.param_values)
    u0_xc = Float64[Float64(fn(p_sym)) for fn in fspec.u0_fns]
    rhs_sp_idxs = Vector{Vector{Int}}(undef, length(fspec.rhs_species))
    rhs_p_idxs = Vector{Vector{Int}}(undef, length(fspec.rhs_species))
    for i in eachindex(fspec.rhs_species)
        rhs_sp_idxs[i] = Int[
            let si = findfirst(==(s), adapted.species_names)
                si === nothing && error("@flow RHS references unknown species `:$s`.")
                si
            end for s in fspec.rhs_species[i]
        ]
        p_names_i = i <= length(fspec.rhs_params) ? fspec.rhs_params[i] : Symbol[]
        rhs_p_idxs[i] = Int[
            let pi = findfirst(==(pn), adapted.parameter_names)
                pi === nothing && error("@flow RHS references unknown parameter `:$pn`.")
                pi
            end for pn in p_names_i
        ]
    end
    rhs_fns = fspec.rhs_fns
    f! = if length(rhs_fns) <= 8
        _FlowRHS(Tuple(rhs_fns), Tuple(rhs_sp_idxs), Tuple(rhs_p_idxs), p_vec)
    else
        _FlowRHS(rhs_fns, rhs_sp_idxs, rhs_p_idxs, p_vec)
    end

    plan = _get_cached_driven_plan(report, exit_grouping)
    nG = length(plan.groups)
    mult_fns = Vector{Any}(nothing, nG)
    mult_sp_idxs = Vector{Vector{Int}}(undef, nG)
    mult_p_idxs = Vector{Vector{Int}}(undef, nG)
    use_raw_xd = falses(nG)
    used_flow_tags = Set{Symbol}()
    _, inf_dists_f = _get_cached_het_dists(report)
    kernels_f = _get_cached_infectivity_kernels(report)
    for g_id in 1:nG
        mult_sp_idxs[g_id] = Int[]
        mult_p_idxs[g_id] = Int[]
        for r_idx in plan.groups[g_id].rx_idxs
            m = adapted.reactions[r_idx].misc
            if m isa NamedTuple && haskey(m, :sellke_rx) && haskey(fspec.rx_multipliers, m.sellke_rx)
                tag = m.sellke_rx
                push!(used_flow_tags, tag)
                mult_fns[g_id] = fspec.rx_multipliers[tag]
                mult_sp_idxs[g_id] = Int[
                    let si = findfirst(==(s), adapted.species_names)
                        si === nothing && error("@flow reaction multiplier references unknown species `:$s`.")
                        si
                    end for s in fspec.rx_mult_species[tag]
                ]
                mp = get(fspec.rx_mult_params, tag, Symbol[])
                mult_p_idxs[g_id] = Int[
                    let pi = findfirst(==(pn), adapted.parameter_names)
                        pi === nothing && error("@flow reaction multiplier references unknown parameter `:$pn`.")
                        pi
                    end for pn in mp
                ]
                # When a mass-action substrate already carries [infectivity]/@infectivity (e.g. `β*exp(-c)/(S+I+R), S + I --> 2I`),
                # the multiplier expression only holds the population denominator and must receive raw counts `u_counts`!
                rx_f = adapted.reactions[r_idx]
                src_f = plan.groups[g_id].src_sp
                has_donor_sub = any(((si, _),) -> si != src_f && (inf_dists_f[si] !== nothing || (kernels_f !== nothing && haskey(kernels_f, si))), rx_f.substrates)
                if !rx_f.only_use_rate && has_donor_sub
                    use_raw_xd[g_id] = true
                elseif !isempty(mult_sp_idxs[g_id])
                    has_het_or_k_in_mult = any(si -> si != src_f && (inf_dists_f[si] !== nothing || (kernels_f !== nothing && haskey(kernels_f, si))), mult_sp_idxs[g_id])
                    has_non_het_sp_in_mult = any(si -> (si == src_f) || (inf_dists_f[si] === nothing && !(kernels_f !== nothing && haskey(kernels_f, si))), mult_sp_idxs[g_id])
                    if has_het_or_k_in_mult && has_non_het_sp_in_mult
                        throw(ArgumentError("@flow rate-form reaction `$(rx_f.id)` mixes heterogeneous/kernel donor species with population species in the same `@flow` expression, which cannot separate weighted numerator from raw denominator. Rewrite in mass-action form (e.g. `β * exp(-c) / (S + I + R), S + I --> 2I`)."))
                    end
                end
                break
            end
        end
    end
    # Reject @flow-dependent rates placed on non-driven reactions (which would otherwise run at placeholder rate 1.0!)
    for r_idx in report.active_reactions
        m = adapted.reactions[r_idx].misc
        if m isa NamedTuple && haskey(m, :sellke_rx) && haskey(fspec.rx_multipliers, m.sellke_rx) &&
           !(m.sellke_rx in used_flow_tags)
            throw(ArgumentError("`@flow`-dependent rate on non-driven reaction `$(adapted.reactions[r_idx].id)` (tag `:$(m.sellke_rx)`) is not supported; `@flow` hazard multipliers may only be placed on driven exit reactions."))
        end
    end
    hm = if any(!isnothing, mult_fns)
        if nG <= 8
            _FlowHazardMult(Tuple(mult_fns), Tuple(mult_sp_idxs), Tuple(mult_p_idxs), p_vec, use_raw_xd)
        else
            _FlowHazardMult(mult_fns, mult_sp_idxs, mult_p_idxs, p_vec, use_raw_xd)
        end
    else
        nothing
    end
    return (ContinuousFlow(u0_xc, f!; hazard_multiplier = hm), p_vec)
end

# ---------------------------------------------------------------------------
# State Pulse Helpers (for transfer_pop / pulse_pop in ScheduledIntervention)
# ---------------------------------------------------------------------------

function _collect_transfer_source_species(ivs::Vector{ScheduledIntervention},
                                          adapted::AdaptedSystem)::Set{Int}
    out = Set{Int}()
    for iv in ivs
        for p in iv.state_pulses
            if p.kind === :transfer && p.source !== nothing
                si = findfirst(==(p.source), adapted.species_names)
                si === nothing && throw(ArgumentError("StatePulse references unknown species `:$(p.source)`."))
                push!(out, si)
            end
        end
    end
    return out
end

function _apply_init_state_pulses!(u0_work::Vector{Int},
                                   ivs_init::Vector{ScheduledIntervention},
                                   adapted::AdaptedSystem,
                                   t0::Float64)
    for iv in ivs_init
        for p in iv.state_pulses
            if p.kind === :transfer
                src = findfirst(==(p.source), adapted.species_names)
                dst = findfirst(==(p.dest), adapted.species_names)
                src === nothing && throw(ArgumentError("StatePulse references unknown source species `:$(p.source)`."))
                dst === nothing && throw(ArgumentError("StatePulse references unknown destination species `:$(p.dest)`."))
                avail = u0_work[src]
                n_move = if p.strict
                    avail >= p.amount ? p.amount :
                        throw(DomainError(p.amount, "Strict transfer_pop(:$(p.source) => :$(p.dest), $(p.amount)) at t=$t0 exceeds available count $avail."))
                else
                    min(p.amount, avail)
                end
                u0_work[src] -= n_move
                u0_work[dst] += n_move
            elseif p.kind === :add
                dst = findfirst(==(p.dest), adapted.species_names)
                dst === nothing && throw(ArgumentError("StatePulse references unknown destination species `:$(p.dest)`."))
                u0_work[dst] += p.amount
            end
        end
    end
    return u0_work
end

@inline function _is_auto_spec_inactive(spec::Union{Nothing, CompiledAutonomousExit})::Bool
    spec === nothing && return true
    spec.policy === :absorbing && return true
    spec.policy === :markov && spec.total_rate <= 0.0 && return true
    if !spec.has_time_dep
        if spec.policy === :branching && !isempty(spec.branch_dists) &&
           all(d -> !_dist_has_finite_mass_strict(d), spec.branch_dists)
            return true
        end
    end
    return false
end

function _sample_inactive_initial_age(noise::AbstractSellkeNoise, ic, sp_name::Symbol,
                                      occ_idx::Int, entity_id::UInt64)::Float64
    if ic === :fresh
        return 0.0
    elseif ic isa InitialHistory
        ages = get(ic.ages, sp_name, nothing)
        return (ages !== nothing && occ_idx <= length(ages)) ? Float64(ages[occ_idx]) : 0.0
    elseif ic isa AgeDensity
        if ic.source isa UnivariateDistribution
            d_age = isfinite(ic.max_age) ? Distributions.truncated(ic.source, 0.0, ic.max_age) : ic.source
            return draw_from_dist(noise, LANE_INIT, d_age, entity_id, 0, 1)
        else
            u_panels = isfinite(ic.max_age) ? 32 : 0
            return _sample_age_from_density(noise, x -> Float64(ic.source(x)), ic.max_age, 1.0, entity_id, 0;
                                            cache_key = nothing,
                                            uniform_panels = u_panels)
        end
    elseif ic isa GrowthAge
        return ic.r > 0.0 ? (draw_exp(noise, LANE_INIT, entity_id, 0, 1) / ic.r) : 0.0
    else
        return 0.0
    end
end

function _remove_auto_occupants_random!(event_heap::BinaryMinHeap{_AutoEvent},
                                        absorbing_list::Vector{Tuple{UInt64, Float64, Float64, Float64, Int, Int}},
                                        src::Int, n_remove::Int,
                                        noise::AbstractSellkeNoise, seq_base::Int)
    vals = event_heap.valtree
    heap_cands = Int[i for i in eachindex(vals) if vals[i].src_u == src]
    n_h = length(heap_cands)
    n_a = length(absorbing_list)
    m = n_h + n_a
    k = min(n_remove, m)
    removed = Tuple{UInt64, Float64, Float64, Float64, Int}[]
    k == 0 && return (removed, event_heap)

    # Partial Fisher-Yates across combined index space 1:n_h (event_heap) and (n_h+1):m (absorbing_list)
    perm = collect(1:m)
    picked_heap = falses(length(vals))
    picked_abs = falses(n_a)
    sizehint!(removed, k)
    for j in 1:k
        r = j + min(m - j, floor(Int, draw_uniform(noise, LANE_PERM, 950_000 + seq_base, src, j) * (m - j + 1)))
        perm[j], perm[r] = perm[r], perm[j]
        slot = perm[j]
        if slot <= n_h
            idx = heap_cands[slot]
            picked_heap[idx] = true
            ev = vals[idx]
            push!(removed, (ev.entity_id, ev.infectivity, ev.enter_time, ev.init_age, ev.hop_step))
        else
            aidx = slot - n_h
            picked_abs[aidx] = true
            ab = absorbing_list[aidx]
            push!(removed, (ab[1], ab[2], ab[3], ab[4], ab[5]))
        end
    end
    if any(picked_abs)
        w = 0
        @inbounds for i in 1:n_a
            if !picked_abs[i]
                w += 1
                absorbing_list[w] = absorbing_list[i]
            end
        end
        resize!(absorbing_list, w)
    end
    new_heap = any(picked_heap) ? BinaryMinHeap(_AutoEvent[vals[i] for i in eachindex(vals) if !picked_heap[i]]) : event_heap
    return (removed, new_heap)
end

function _apply_hybrid_state_pulses!(pulses::Vector{StatePulse}, t::Float64,
                                     adapted::AdaptedSystem, plan::_DrivenPlan,
                                     auto_exits_vec::Vector{Union{Nothing, CompiledAutonomousExit}},
                                     inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
                                     has_het_inf::Bool, kernel_vec, active_inf_pool,
                                     pools::Vector{_DrivenClassPool}, use_pools::Bool,
                                     Λ::Vector{Float64}, event_heap::BinaryMinHeap{_AutoEvent},
                                     absorbing_occ::Vector{Vector{Tuple{UInt64, Float64, Float64, Float64, Int, Int}}},
                                     track_absorbing::BitVector,
                                     u::Vector{Int}, u_counts::Vector{Float64}, u_eff::Vector{Float64},
                                     noise::AbstractSellkeNoise, st,
                                     driven_inf_weights::Vector{Dict{UInt64, Float64}},
                                     u_eff_exp::Union{Nothing, Vector{Int}} = nothing,
                                     Λ_val::Union{Nothing, Vector{Float64}} = nothing,
                                     Λ_exp::Union{Nothing, Vector{Int}} = nothing,
                                     total_Λ::Union{Nothing, Vector{Float64}} = nothing)
    isempty(pulses) && return (false, event_heap)
    changed = false
    is_auto = plan.is_auto
    driven_to_class_vec = plan.driven_to_class_vec
    groups_by_class = plan.groups_by_class

    for p in pulses
        if p.kind === :transfer
            src = findfirst(==(p.source), adapted.species_names)
            dst = findfirst(==(p.dest), adapted.species_names)
            src === nothing && throw(ArgumentError("StatePulse references unknown source species `:$(p.source)`."))
            dst === nothing && throw(ArgumentError("StatePulse references unknown destination species `:$(p.dest)`."))
            avail = u[src]
            n_move = if p.strict
                avail >= p.amount ? p.amount :
                    throw(DomainError(p.amount, "Strict transfer_pop(:$(p.source) => :$(p.dest), $(p.amount)) at t=$t exceeds available count $avail."))
            else
                min(p.amount, avail)
            end
            n_move <= 0 && continue
            src == dst && continue

            # Remove n_move individuals from src
            u[src] -= n_move
            u_counts[src] = Float64(u[src])
            removed_occ = Tuple{UInt64, Float64, Float64, Float64, Int}[]
            if is_auto[src]
                st.entry_agent_seq += 1
                removed_occ, event_heap = _remove_auto_occupants_random!(
                    event_heap, absorbing_occ[src], src, n_move, noise, st.entry_agent_seq
                )
                has_k_src = _has_kernel(kernel_vec, src)
                w_rem_tot = 0.0
                for (rem_eid, rem_ι, _, _, _) in removed_occ
                    w_rem_tot += rem_ι
                    if has_k_src && active_inf_pool !== nothing
                        _remove_active_infective!(active_inf_pool, rem_eid)
                    end
                end
                if has_het_inf && inf_dists[src] !== nothing && !has_k_src
                    _sub_u_eff_exact!(u_eff, src, u[src], w_rem_tot, event_heap, absorbing_occ, driven_inf_weights, nothing, nothing, u_eff_exp)
                elseif (!has_het_inf || inf_dists[src] === nothing) && !has_k_src
                    u_eff[src] = Float64(u[src])
                end
            else
                src_c = driven_to_class_vec[src]
                has_k_src = _has_kernel(kernel_vec, src)
                has_d_inf_src = has_het_inf && inf_dists[src] !== nothing
                if use_pools && src_c != 0
                    for _ in 1:n_move
                        st.entry_agent_seq += 1
                        rem_eid = _pop_random_active!(pools[src_c], noise, st.entry_agent_seq, 1)
                        if has_d_inf_src && !has_k_src
                            w_old = pop!(driven_inf_weights[src], rem_eid, 1.0)
                            _sub_u_eff_exact!(u_eff, src, u[src], w_old, event_heap, absorbing_occ, driven_inf_weights, nothing, nothing, u_eff_exp)
                        end
                        if has_k_src && active_inf_pool !== nothing
                            _remove_active_infective!(active_inf_pool, rem_eid)
                            pop!(driven_inf_weights[src], rem_eid, 1.0)
                        end
                    end
                end
                if !has_d_inf_src && !has_k_src
                    u_eff[src] = Float64(u[src])
                end
            end

            # Insert n_move individuals into dst
            u[dst] = Base.Checked.checked_add(u[dst], n_move)
            u_counts[dst] = Float64(u[dst])
            if is_auto[dst]
                spec = auto_exits_vec[dst]
                has_k_dst = _has_kernel(kernel_vec, dst)
                same_inf_dist = is_auto[src] && has_het_inf &&
                                inf_dists[src] !== nothing && inf_dists[dst] == inf_dists[src]
                for m_idx in 1:n_move
                    reused_occ = is_auto[src] && m_idx <= length(removed_occ)
                    eid = if reused_occ
                        removed_occ[m_idx][1]
                    else
                        st.entry_agent_seq += 1
                        pack_entity_id(30000, st.entry_agent_seq)
                    end
                    next_hop = reused_occ ? (removed_occ[m_idx][5] + 1) : 1
                    d_inf = has_het_inf ? inf_dists[dst] : nothing
                    ι = if d_inf === nothing
                        1.0
                    elseif same_inf_dist && reused_occ
                        removed_occ[m_idx][2]
                    else
                        draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dst, next_hop)
                    end
                    if d_inf !== nothing && !has_k_dst
                        u_eff_exp === nothing ? (u_eff[dst] += ι) : _add_u_eff_scaled!(u_eff, u_eff_exp, dst, ι)
                    elseif !has_k_dst
                        u_eff[dst] += 1.0
                    end
                    if has_k_dst && active_inf_pool !== nothing
                        _add_active_infective!(active_inf_pool, eid, dst, t, 0.0, ι)
                    end
                    if !_is_auto_spec_inactive(spec)
                        τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, eid, next_hop, t)
                        if isfinite(τ)
                            st.ev_seq += 1
                            push!(event_heap, _AutoEvent(t + τ, st.ev_seq, eid, dst, u_next, rx_next, next_hop, ι, t, 0.0, t + τ, st.cur_epoch))
                        elseif track_absorbing[dst]
                            push!(absorbing_occ[dst], (eid, ι, t, 0.0, next_hop, st.cur_epoch))
                        end
                    elseif track_absorbing[dst]
                        push!(absorbing_occ[dst], (eid, ι, t, 0.0, next_hop, st.cur_epoch))
                    end
                end
            else
                dst_c = driven_to_class_vec[dst]
                has_k_dst = _has_kernel(kernel_vec, dst)
                d_inf_dst = has_het_inf ? inf_dists[dst] : nothing
                if use_pools && dst_c != 0
                    for _ in 1:n_move
                        eid_d = _insert_reentrant!(pools[dst_c], Λ, groups_by_class[dst_c], noise;
                                                   total_Λ = total_Λ, Λ_val = Λ_val, Λ_exp = Λ_exp)
                        if d_inf_dst !== nothing || has_k_dst
                            ι_d = d_inf_dst === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf_dst, eid_d, dst, 1)
                            driven_inf_weights[dst][eid_d] = ι_d
                            if d_inf_dst !== nothing && !has_k_dst
                                u_eff_exp === nothing ? (u_eff[dst] += ι_d) : _add_u_eff_scaled!(u_eff, u_eff_exp, dst, ι_d)
                            end
                            if has_k_dst && active_inf_pool !== nothing
                                _add_active_infective!(active_inf_pool, eid_d, dst, t, 0.0, ι_d)
                            end
                        end
                    end
                end
                if d_inf_dst === nothing && !has_k_dst
                    u_eff[dst] = Float64(u[dst])
                end
            end
            changed = true

        elseif p.kind === :add
            dst = findfirst(==(p.dest), adapted.species_names)
            dst === nothing && throw(ArgumentError("StatePulse references unknown destination species `:$(p.dest)`."))
            n_add = p.amount
            n_add <= 0 && continue
            u[dst] = Base.Checked.checked_add(u[dst], n_add)
            u_counts[dst] = Float64(u[dst])
            if is_auto[dst]
                spec = auto_exits_vec[dst]
                has_k_dst = _has_kernel(kernel_vec, dst)
                for _ in 1:n_add
                    st.entry_agent_seq += 1
                    eid = pack_entity_id(30000, st.entry_agent_seq)
                    d_inf = has_het_inf ? inf_dists[dst] : nothing
                    ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dst, 1)
                    if d_inf !== nothing && !has_k_dst
                        u_eff_exp === nothing ? (u_eff[dst] += ι) : _add_u_eff_scaled!(u_eff, u_eff_exp, dst, ι)
                    elseif !has_k_dst
                        u_eff[dst] += 1.0
                    end
                    if has_k_dst && active_inf_pool !== nothing
                        _add_active_infective!(active_inf_pool, eid, dst, t, 0.0, ι)
                    end
                    if !_is_auto_spec_inactive(spec)
                        τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, eid, 1, t)
                        if isfinite(τ)
                            st.ev_seq += 1
                            push!(event_heap, _AutoEvent(t + τ, st.ev_seq, eid, dst, u_next, rx_next, 1, ι, t, 0.0, t + τ, st.cur_epoch))
                        elseif track_absorbing[dst]
                            push!(absorbing_occ[dst], (eid, ι, t, 0.0, 1, st.cur_epoch))
                        end
                    elseif track_absorbing[dst]
                        push!(absorbing_occ[dst], (eid, ι, t, 0.0, 1, st.cur_epoch))
                    end
                end
            else
                dst_c = driven_to_class_vec[dst]
                has_k_dst = _has_kernel(kernel_vec, dst)
                d_inf_dst = has_het_inf ? inf_dists[dst] : nothing
                if use_pools && dst_c != 0
                    for _ in 1:n_add
                        eid_d = _insert_reentrant!(pools[dst_c], Λ, groups_by_class[dst_c], noise;
                                                   total_Λ = total_Λ, Λ_val = Λ_val, Λ_exp = Λ_exp)
                        if d_inf_dst !== nothing || has_k_dst
                            ι_d = d_inf_dst === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf_dst, eid_d, dst, 1)
                            driven_inf_weights[dst][eid_d] = ι_d
                            if d_inf_dst !== nothing && !has_k_dst
                                u_eff_exp === nothing ? (u_eff[dst] += ι_d) : _add_u_eff_scaled!(u_eff, u_eff_exp, dst, ι_d)
                            end
                            if has_k_dst && active_inf_pool !== nothing
                                _add_active_infective!(active_inf_pool, eid_d, dst, t, 0.0, ι_d)
                            end
                        end
                    end
                end
                if d_inf_dst === nothing && !has_k_dst
                    u_eff[dst] = Float64(u[dst])
                end
            end
            changed = true
        end
    end
    return (changed, event_heap)
end

# ---------------------------------------------------------------------------
# Compile @infectivity kernels if present on AdaptedSystem (zero-alloc bound!)
# ---------------------------------------------------------------------------

struct _BoundKernel{F}
    fn::F
    p_sym::Dict{Symbol, Float64}
end
@inline (bk::_BoundKernel{F})(τ::Real) where {F} = float(bk.fn(bk.p_sym, τ))

@inline function _bind_infectivity_kernel(ik::InfectivityKernel, p_sym::Dict{Symbol, Float64})
    if ik.bind_fn !== nothing
        return ik.bind_fn(p_sym)
    end
    return _BoundKernel(ik.kernel_fn, p_sym)
end

function _compile_infectivity_kernels(adapted::AdaptedSystem, param_values::Dict{Any, Float64})
    kernels = Dict{Int, Any}()  # species_idx => concrete callable (τ -> Real)
    meta = adapted.system_metadata
    if meta !== nothing
        p_sym = _param_symbol_dict(adapted, param_values)
        for (_, v) in meta.species_specs
            if v isa InfectivityKernel
                sp_idx = findfirst(==(v.species), adapted.species_names)
                if sp_idx !== nothing
                    kernels[sp_idx] = _bind_infectivity_kernel(v, p_sym)
                end
            elseif v isa SpeciesSellkeSpec && v.infectivity_kernel !== nothing
                ik = v.infectivity_kernel
                sp_idx = findfirst(==(ik.species), adapted.species_names)
                if sp_idx !== nothing
                    kernels[sp_idx] = _bind_infectivity_kernel(ik, p_sym)
                end
            end
        end
    end
    return kernels
end

function _get_cached_infectivity_kernels(report::CompilationReport)::Union{Nothing, Dict{Int, Any}}
    c = report.cache
    Base.@lock c.lock begin
        if c.infectivity_kernels === nothing
            c.infectivity_kernels = _compile_infectivity_kernels(report.structural.adapted, report.param_values)
        end
        d = c.infectivity_kernels::Dict{Int, Any}
        return isempty(d) ? nothing : d
    end
end

# ---------------------------------------------------------------------------
# Active Renewal Individual Tracker (for @infectivity age-of-infection kernels)
# ---------------------------------------------------------------------------

mutable struct _ActiveInfective
    entity_id::UInt64
    comp_idx::Int
    enter_time::Float64
    initial_age::Float64
    infectivity_mult::Float64
end

# Dense swap-remove Structure-of-Arrays pool for zero-hashing ODE RHS iteration
struct _ActiveInfectivePool
    eids::Vector{UInt64}
    comp_idx::Vector{Int}
    enter_time::Vector{Float64}
    initial_age::Vector{Float64}
    inf_mult::Vector{Float64}
    pos::Dict{UInt64, Int}
end

_ActiveInfectivePool() = _ActiveInfectivePool(UInt64[], Int[], Float64[], Float64[], Float64[], Dict{UInt64, Int}())

@inline function _add_active_infective!(pool::_ActiveInfectivePool, eid::UInt64, comp::Int,
                                        enter_t::Float64, init_age::Float64, mult::Float64)
    idx = get(pool.pos, eid, 0)
    if idx > 0
        @inbounds begin
            pool.comp_idx[idx] = comp
            pool.enter_time[idx] = enter_t
            pool.initial_age[idx] = init_age
            pool.inf_mult[idx] = mult
        end
    else
        push!(pool.eids, eid)
        push!(pool.comp_idx, comp)
        push!(pool.enter_time, enter_t)
        push!(pool.initial_age, init_age)
        push!(pool.inf_mult, mult)
        pool.pos[eid] = length(pool.eids)
    end
    return nothing
end

@inline function _remove_active_infective!(pool::_ActiveInfectivePool, eid::UInt64)
    idx = get(pool.pos, eid, 0)
    idx == 0 && return nothing
    last_idx = length(pool.eids)
    if idx != last_idx
        @inbounds begin
            last_eid = pool.eids[last_idx]
            pool.eids[idx] = last_eid
            pool.comp_idx[idx] = pool.comp_idx[last_idx]
            pool.enter_time[idx] = pool.enter_time[last_idx]
            pool.initial_age[idx] = pool.initial_age[last_idx]
            pool.inf_mult[idx] = pool.inf_mult[last_idx]
            pool.pos[last_eid] = idx
        end
    end
    pop!(pool.eids)
    pop!(pool.comp_idx)
    pop!(pool.enter_time)
    pop!(pool.initial_age)
    pop!(pool.inf_mult)
    delete!(pool.pos, eid)
    return nothing
end

struct _KernelTable{N, FT <: Tuple}
    has_kernel::Vector{Bool}
    sp_idxs::NTuple{N, Int}
    fns::FT
end

@inline _has_kernel(::Nothing, ::Int) = false
@inline _has_kernel(kt::_KernelTable, sp::Int) = @inbounds kt.has_kernel[sp]
@inline _has_kernel(kv::Vector{Any}, sp::Int) = @inbounds kv[sp] !== nothing

@inline _eval_kernel_tuple(::Int, ::Float64, ::Tuple{}, ::Tuple{}) = 0.0
@inline function _eval_kernel_tuple(ci::Int, age::Float64, sp_idxs::Tuple, fns::Tuple)
    if first(sp_idxs) == ci
        return Float64(first(fns)(age))
    end
    return _eval_kernel_tuple(ci, age, Base.tail(sp_idxs), Base.tail(fns))
end

function _kernels_to_vec(kernels::Union{Nothing, Dict{Int, Any}}, n_sp::Int)
    (kernels === nothing || isempty(kernels)) && return nothing
    if length(kernels) <= 8
        has_k = fill(false, n_sp)
        pairs_sorted = sort!(collect(kernels); by = first)
        sp_idxs = Tuple(first(p) for p in pairs_sorted)
        fns = Tuple(last(p) for p in pairs_sorted)
        for sp in sp_idxs
            has_k[sp] = true
        end
        return _KernelTable(has_k, sp_idxs, fns)
    end
    kv = Vector{Any}(nothing, n_sp)
    for (sp, fn) in kernels
        kv[sp] = fn
    end
    return kv
end

@inline function _update_kernel_u_eff!(u_counts::Vector{Float64}, u_eff::Vector{Float64}, u::Vector{Int},
                                       inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
                                       has_het_inf::Bool,
                                       ::Nothing, ::Nothing, ::Float64)
    if !has_het_inf
        @inbounds for i in eachindex(u)
            fv = Float64(u[i])
            u_counts[i] = fv
            u_eff[i] = fv
        end
    else
        @inbounds for i in eachindex(u)
            fv = Float64(u[i])
            u_counts[i] = fv
            if u[i] == 0
                u_eff[i] = 0.0
            elseif inf_dists[i] === nothing
                u_eff[i] = fv
            end
        end
    end
    return nothing
end

function _update_kernel_u_eff!(u_counts::Vector{Float64}, u_eff::Vector{Float64}, u::Vector{Int},
                               inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
                               has_het_inf::Bool,
                               kt::_KernelTable{N, FT},
                               active_pool::_ActiveInfectivePool, t::Float64) where {N, FT}
    has_k = kt.has_kernel
    @inbounds for i in eachindex(u)
        fv = Float64(u[i])
        u_counts[i] = fv
        if has_k[i]
            u_eff[i] = 0.0
        elseif u[i] == 0
            u_eff[i] = 0.0
        elseif !has_het_inf || inf_dists[i] === nothing
            u_eff[i] = fv
        end
    end
    e_comp = active_pool.comp_idx
    e_ent = active_pool.enter_time
    e_age = active_pool.initial_age
    e_mul = active_pool.inf_mult
    sp_idxs = kt.sp_idxs
    fns = kt.fns
    @inbounds for i in eachindex(e_comp)
        ci = e_comp[i]
        has_k[ci] || continue
        age = (t - e_ent[i]) + e_age[i]
        age < 0.0 && (age = 0.0)
        val = _eval_kernel_tuple(ci, age, sp_idxs, fns)
        (!isfinite(val) || val < -1e-12) &&
            throw(DomainError(val, "Invalid infectivity kernel value $val at age=$age for species #$ci."))
        if val > 0.0
            u_eff[ci] += e_mul[i] * val
        end
    end
    return nothing
end

function _update_kernel_u_eff!(u_counts::Vector{Float64}, u_eff::Vector{Float64}, u::Vector{Int},
                               inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
                               has_het_inf::Bool,
                               kernel_vec::Vector{Any},
                               active_pool::_ActiveInfectivePool, t::Float64)
    @inbounds for i in eachindex(u)
        fv = Float64(u[i])
        u_counts[i] = fv
        if kernel_vec[i] !== nothing
            u_eff[i] = 0.0
        elseif u[i] == 0
            u_eff[i] = 0.0
        elseif !has_het_inf || inf_dists[i] === nothing
            u_eff[i] = fv
        end
    end
    e_comp = active_pool.comp_idx
    e_ent = active_pool.enter_time
    e_age = active_pool.initial_age
    e_mul = active_pool.inf_mult
    @inbounds for i in eachindex(e_comp)
        ci = e_comp[i]
        kfn = kernel_vec[ci]
        kfn === nothing && continue
        age = (t - e_ent[i]) + e_age[i]
        age < 0.0 && (age = 0.0)
        val = Float64(kfn(age))
        (!isfinite(val) || val < -1e-12) &&
            throw(DomainError(val, "Invalid infectivity kernel value $val at age=$age for species #$ci."))
        if val > 0.0
            u_eff[ci] += e_mul[i] * val
        end
    end
    return nothing
end

# Legacy 7-arg signature kept for discrete.jl until Phase 5 updates it
@inline function _update_kernel_u_eff!(u_eff::Vector{Float64}, u::Vector{Int},
                                       inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
                                       has_het_inf::Bool,
                                       ::Nothing, ::Nothing, ::Float64)
    if !has_het_inf
        @inbounds for i in eachindex(u)
            u_eff[i] = Float64(u[i])
        end
    else
        @inbounds for i in eachindex(u)
            if u[i] == 0
                u_eff[i] = 0.0
            elseif inf_dists[i] === nothing
                u_eff[i] = Float64(u[i])
            end
        end
    end
    return nothing
end

function _update_kernel_u_eff!(u_eff::Vector{Float64}, u::Vector{Int},
                               inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
                               has_het_inf::Bool,
                               kernels::Dict{Int, Any},
                               active_map::Dict{UInt64, _ActiveInfective}, t::Float64)
    @inbounds for i in eachindex(u)
        if haskey(kernels, i)
            u_eff[i] = 0.0
        elseif u[i] == 0
            u_eff[i] = 0.0
        elseif !has_het_inf || inf_dists[i] === nothing
            u_eff[i] = Float64(u[i])
        end
    end
    for (_, rec) in active_map
        kfn = get(kernels, rec.comp_idx, nothing)
        kfn === nothing && continue
        age = max(0.0, (t - rec.enter_time) + rec.initial_age)
        val = kfn(age)
        if val > 0.0
            u_eff[rec.comp_idx] += rec.infectivity_mult * val
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Core `SellkeHybrid` Engine (M3a CalendarTime/Analytic + M3b CHV/Thinning/Quadrature)
# ---------------------------------------------------------------------------

@inline function _eval_flow_hm_scaled(hm, xc_cur, u_counts, u_eff, u,
                                      u_eff_exp::Union{Nothing, Vector{Int}},
                                      g_id::Int, t_cur, has_het_inf::Bool, has_k::Bool)
    use_raw = (hm isa _FlowHazardMult && hm.use_raw_xd[g_id])
    if use_raw
        return hm(xc_cur, u_counts, g_id, t_cur)
    elseif !(has_het_inf || has_k)
        return hm(xc_cur, u, g_id, t_cur)
    elseif u_eff_exp === nothing || !any(!=(0), u_eff_exp)
        return hm(xc_cur, u_eff, g_id, t_cur)
    else
        # Scale u_eff with u_eff_exp; if scaling overflows for a linear single-species @flow multiplier
        # (e.g. β * exp(-W) * I with I_eff = 2e308 and β = 1e-308), evaluate on unscaled u_eff and ldexp!
        T = eltype(u_eff)
        n_sp = length(u_eff)
        xd_sc = Vector{T}(undef, n_sp)
        any_ov = false
        @inbounds for i in 1:n_sp
            ei = u_eff_exp[i]
            vi = ei == 0 ? u_eff[i] : _safe_ldexp_scale(u_eff[i], ei)
            xd_sc[i] = vi
            if ei != 0 && !isfinite(_primal_f64(vi))
                any_ov = true
            end
        end
        m = hm(xc_cur, xd_sc, g_id, t_cur)
        if any_ov && !isfinite(_primal_f64(m)) && hm isa _FlowHazardMult
            sp_idxs = @inbounds hm.mult_sp_idxs[g_id]
            if !isempty(sp_idxs)
                e_shared = u_eff_exp[sp_idxs[1]]
                if e_shared != 0 && all(si -> u_eff_exp[si] == e_shared, sp_idxs)
                    m1 = hm(xc_cur, u_eff, g_id, t_cur)
                    m1p = _primal_f64(m1)
                    if isfinite(m1p) && m1p != 0.0
                        xd_half = T[0.5 * u_eff[i] for i in 1:n_sp]
                        m2 = hm(xc_cur, xd_half, g_id, t_cur)
                        m2p = _primal_f64(m2)
                        if isfinite(m2p) && abs(m1p - 2.0 * m2p) <= 1e-9 * abs(m1p)
                            return _safe_ldexp_scale(m1, e_shared)
                        end
                    end
                end
            end
        end
        return m
    end
end

function _eval_hybrid_hazards!(
    gh::Vector{Float64}, er::Vector{Float64}, h_buf::Vector{Float64}, h_alt_buf::Vector{Float64},
    u_counts::Vector{Float64}, u_eff::Vector{Float64}, u::Vector{Int},
    xc_cur::AbstractVector{Float64}, t_cur::Float64,
    driven_h_eval::_CompiledHazards{FH},
    driven_het_base_eval::_CompiledHazards{FB},
    het_rx_mode::Vector{Int},
    entry_eval::_CompiledHazards{FE},
    cflow::CF,
    groups::Vector{_DrivenExitGroup},
    grp_rx_pos::Vector{Vector{Int}},
    has_driven_rxs::Bool,
    has_entries::Bool,
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    kernel_vec::K,
    active_inf_pool::AM,
    u_eff_exp::Union{Nothing, Vector{Int}} = nothing;
    trial_stage::Bool = false,
    h_exp::Union{Nothing, Vector{Int}} = nothing,
    gh_exp::Union{Nothing, Vector{Int}} = nothing
) where {FH, FB, FE, CF, K, AM}
    _update_kernel_u_eff!(u_counts, u_eff, u, inf_dists, has_het_inf, kernel_vec, active_inf_pool, t_cur)
    if u_eff_exp !== nothing
        @inbounds for i in eachindex(u)
            if u[i] == 0 || inf_dists[i] === nothing
                u_eff_exp[i] = 0
            end
        end
    end
    const_tol = 1e-12
    if has_driven_rxs
        if !has_het_inf && K === Nothing
            driven_h_eval.eval!(h_buf, u_counts, t_cur)
            h_exp !== nothing && fill!(h_exp, 0)
        else
            # Preserve raw head-count denominators (e.g. N = S + I + R) under both
            # [infectivity = Dist] and @infectivity age-of-infection kernels!
            _eval_driven_hazards_het!(h_buf, h_alt_buf, driven_h_eval,
                                      driven_het_base_eval, het_rx_mode,
                                      u_counts, u_eff, t_cur, u_eff_exp, h_exp)
        end
    end
    nG = length(groups)
    @inbounds for g_id in 1:nG
        grp = groups[g_id]
        if u[grp.src_sp] == 0
            gh[g_id] = 0.0
            gh_exp !== nothing && (gh_exp[g_id] = 0)
        elseif gh_exp !== nothing
            gv = 0.0
            ge = 0
            rpos = grp_rx_pos[g_id]
            for k in eachindex(rpos)
                idx_r = rpos[k]
                hr = h_buf[idx_r]
                if !isfinite(hr) || hr < -const_tol
                    throw(DomainError(hr, "Invalid per-capita hazard $hr for reaction #$(grp.rx_idxs[k]) at t=$t_cur, u=$u."))
                end
                if hr > 0.0
                    gv, ge = _lr_me_add(gv, ge, hr, h_exp === nothing ? 0 : h_exp[idx_r])
                end
            end
            if CF !== Nothing && cflow.hazard_multiplier !== nothing
                hm = cflow.hazard_multiplier
                m = Float64(_eval_flow_hm_scaled(hm, xc_cur, u_counts, u_eff, u, u_eff_exp, g_id, t_cur, has_het_inf, K !== Nothing))
                if !isfinite(m) || m < -const_tol
                    if trial_stage
                        gh[g_id] = NaN
                        gh_exp[g_id] = 0
                        return nothing
                    end
                    throw(DomainError(m, "Invalid ContinuousFlow hazard_multiplier $m for group $g_id at t=$t_cur."))
                end
                if m > 0.0 && gv > 0.0
                    gv, ge = _lr_me_mul(gv, ge, m, 0)
                else
                    gv, ge = 0.0, 0
                end
            end
            if gv == 0.0
                gh[g_id] = 0.0
                gh_exp[g_id] = 0
            else
                fval = _lr_me_to_f64(gv, ge)
                if isfinite(fval) && fval > 0.0
                    gh[g_id] = fval
                    gh_exp[g_id] = 0
                else
                    gh[g_id] = gv
                    gh_exp[g_id] = ge
                end
            end
        else
            acc = 0.0
            rpos = grp_rx_pos[g_id]
            for k in eachindex(rpos)
                idx_r = rpos[k]
                hr = h_buf[idx_r]
                if !isfinite(hr) || hr < -const_tol
                    throw(DomainError(hr, "Invalid per-capita hazard $hr for reaction #$(grp.rx_idxs[k]) at t=$t_cur, u=$u."))
                end
                if hr > 0.0
                    acc += (h_exp === nothing || h_exp[idx_r] == 0) ? hr : _lr_me_to_f64(hr, h_exp[idx_r])
                end
            end
            if CF !== Nothing && cflow.hazard_multiplier !== nothing
                hm = cflow.hazard_multiplier
                m = Float64(_eval_flow_hm_scaled(hm, xc_cur, u_counts, u_eff, u, u_eff_exp, g_id, t_cur, has_het_inf, K !== Nothing))
                if !isfinite(m) || m < -const_tol
                    if trial_stage
                        gh[g_id] = NaN
                        return nothing
                    end
                    throw(DomainError(m, "Invalid ContinuousFlow hazard_multiplier $m for group $g_id at t=$t_cur."))
                end
                acc *= m > 0.0 ? m : 0.0
            end
            if !isfinite(acc)
                if trial_stage
                    gh[g_id] = NaN
                    return nothing
                end
                throw(DomainError(acc, "Aggregate per-capita hazard overflowed Float64 for group $g_id at t=$t_cur."))
            end
            gh[g_id] = acc
        end
    end
    if has_entries
        entry_eval.eval!(er, u_counts, t_cur)
        @inbounds for k in eachindex(er)
            ek = er[k]
            if !isfinite(ek) || ek < -const_tol
                throw(DomainError(ek, "Invalid entry rate $ek for entry channel #$k at t=$t_cur, u=$u."))
            end
            if ek < 0.0
                er[k] = 0.0
            end
        end
    end
    return nothing
end

# Concrete callable ODE RHS & event-stop structs (zero closure boxing per step!)
struct _CalTimeRHS{FH, FB, FE, CF, K, AM}
    n_xc::Int
    nG::Int
    nE::Int
    dxc_buf::Vector{Float64}
    gh_tmp::Vector{Float64}
    er_tmp::Vector{Float64}
    h_buf::Vector{Float64}
    h_alt_buf::Vector{Float64}
    u_counts::Vector{Float64}
    u_eff::Vector{Float64}
    u::Vector{Int}
    driven_h_eval::_CompiledHazards{FH}
    driven_het_base_eval::_CompiledHazards{FB}
    het_rx_mode::Vector{Int}
    entry_eval::_CompiledHazards{FE}
    cflow::CF
    groups::Vector{_DrivenExitGroup}
    grp_rx_pos::Vector{Vector{Int}}
    has_driven_rxs::Bool
    has_entries::Bool
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}}
    has_het_inf::Bool
    kernel_vec::K
    active_inf_pool::AM
    u_eff_exp::Union{Nothing, Vector{Int}}
    ov_scale::Union{Nothing, Vector{Float64}}
end

# 25-argument compatibility constructor defaulting `ov_scale = nothing`
_CalTimeRHS(n_xc::Int, nG::Int, nE::Int, dxc_buf::Vector{Float64},
            gh_tmp::Vector{Float64}, er_tmp::Vector{Float64},
            h_buf::Vector{Float64}, h_alt_buf::Vector{Float64},
            u_counts::Vector{Float64}, u_eff::Vector{Float64}, u::Vector{Int},
            driven_h_eval::_CompiledHazards{FH}, driven_het_base_eval::_CompiledHazards{FB},
            het_rx_mode::Vector{Int}, entry_eval::_CompiledHazards{FE},
            cflow::CF, groups::Vector{_DrivenExitGroup}, grp_rx_pos::Vector{Vector{Int}},
            has_driven_rxs::Bool, has_entries::Bool,
            inf_dists::Vector{Union{Nothing, UnivariateDistribution}}, has_het_inf::Bool,
            kernel_vec::K, active_inf_pool::AM,
            u_eff_exp::Union{Nothing, Vector{Int}}) where {FH, FB, FE, CF, K, AM} =
    _CalTimeRHS(n_xc, nG, nE, dxc_buf, gh_tmp, er_tmp, h_buf, h_alt_buf,
                u_counts, u_eff, u, driven_h_eval, driven_het_base_eval,
                het_rx_mode, entry_eval, cflow, groups, grp_rx_pos,
                has_driven_rxs, has_entries, inf_dists, has_het_inf,
                kernel_vec, active_inf_pool, u_eff_exp, nothing)

# 24-argument compatibility constructor defaulting `u_eff_exp = nothing, ov_scale = nothing`
_CalTimeRHS(n_xc::Int, nG::Int, nE::Int, dxc_buf::Vector{Float64},
            gh_tmp::Vector{Float64}, er_tmp::Vector{Float64},
            h_buf::Vector{Float64}, h_alt_buf::Vector{Float64},
            u_counts::Vector{Float64}, u_eff::Vector{Float64}, u::Vector{Int},
            driven_h_eval::_CompiledHazards{FH}, driven_het_base_eval::_CompiledHazards{FB},
            het_rx_mode::Vector{Int}, entry_eval::_CompiledHazards{FE},
            cflow::CF, groups::Vector{_DrivenExitGroup}, grp_rx_pos::Vector{Vector{Int}},
            has_driven_rxs::Bool, has_entries::Bool,
            inf_dists::Vector{Union{Nothing, UnivariateDistribution}}, has_het_inf::Bool,
            kernel_vec::K, active_inf_pool::AM) where {FH, FB, FE, CF, K, AM} =
    _CalTimeRHS(n_xc, nG, nE, dxc_buf, gh_tmp, er_tmp, h_buf, h_alt_buf,
                u_counts, u_eff, u, driven_h_eval, driven_het_base_eval,
                het_rx_mode, entry_eval, cflow, groups, grp_rx_pos,
                has_driven_rxs, has_entries, inf_dists, has_het_inf,
                kernel_vec, active_inf_pool, nothing, nothing)

function (f::_CalTimeRHS{FH, FB, FE, CF, K, AM})(dy::Vector{Float64}, y::Vector{Float64}, tau::Float64) where {FH, FB, FE, CF, K, AM}
    n_xc = f.n_xc
    if CF !== Nothing && n_xc > 0
        f.cflow.f!(f.dxc_buf, @view(y[1:n_xc]), f.u, tau)
        @inbounds for i in 1:n_xc
            dy[i] = f.dxc_buf[i]
        end
    end
    _eval_hybrid_hazards!(f.gh_tmp, f.er_tmp, f.h_buf, f.h_alt_buf, f.u_counts, f.u_eff, f.u,
                          @view(y[1:n_xc]), tau,
                          f.driven_h_eval, f.driven_het_base_eval, f.het_rx_mode, f.entry_eval,
                          f.cflow, f.groups, f.grp_rx_pos, f.has_driven_rxs, f.has_entries,
                          f.inf_dists, f.has_het_inf, f.kernel_vec, f.active_inf_pool, f.u_eff_exp;
                          trial_stage = true)
    nG = f.nG
    ovs = f.ov_scale
    @inbounds for g in 1:nG
        gh_g = f.gh_tmp[g]
        dy[n_xc + g] = (ovs !== nothing && ovs[g] != 1.0) ? _lr_safe_prod2(gh_g, ovs[g]) : gh_g
    end
    @inbounds for e in 1:f.nE
        dy[n_xc + nG + e] = f.er_tmp[e]
    end
    return nothing
end

function (f::_CalTimeRHS{FH, FB, FE, CF, K, AM})(dy::AbstractVector, y::AbstractVector, tau::Real) where {FH, FB, FE, CF, K, AM}
    n_xc = f.n_xc
    nG = f.nG
    nE = f.nE
    T = promote_type(eltype(dy), eltype(y), typeof(tau), Float64)
    if CF !== Nothing && n_xc > 0
        dxc = Vector{T}(undef, n_xc)
        f.cflow.f!(dxc, @view(y[1:n_xc]), f.u, tau)
        @inbounds for i in 1:n_xc
            dy[i] = dxc[i]
        end
    end
    n_sp = length(f.u)
    uc_T = Vector{T}(undef, n_sp)
    ue_T = Vector{T}(undef, n_sp)
    @inbounds for i in 1:n_sp
        fv = T(f.u[i])
        uc_T[i] = fv
        ue_T[i] = (f.has_het_inf && f.inf_dists[i] !== nothing) ? T(f.u_eff[i]) : fv
    end
    if K !== Nothing && f.active_inf_pool !== nothing
        kt = f.kernel_vec
        if kt isa _KernelTable
            @inbounds for i in 1:n_sp
                kt.has_kernel[i] && (ue_T[i] = zero(T))
            end
            ap = f.active_inf_pool
            @inbounds for i in eachindex(ap.comp_idx)
                ci = ap.comp_idx[i]
                kt.has_kernel[ci] || continue
                age = (tau - ap.enter_time[i]) + ap.initial_age[i]
                if age < zero(T)
                    age = zero(T)
                end
                val = _eval_kernel_tuple_gen(ci, age, kt.sp_idxs, kt.fns)
                if val > zero(T)
                    ue_T[ci] += ap.inf_mult[i] * val
                end
            end
        elseif kt isa Vector{Any}
            @inbounds for i in 1:n_sp
                kt[i] !== nothing && (ue_T[i] = zero(T))
            end
            ap = f.active_inf_pool
            @inbounds for i in eachindex(ap.comp_idx)
                ci = ap.comp_idx[i]
                kfn = kt[ci]
                kfn === nothing && continue
                age = (tau - ap.enter_time[i]) + ap.initial_age[i]
                if age < zero(T)
                    age = zero(T)
                end
                val = kfn(age)
                if val > zero(T)
                    ue_T[ci] += ap.inf_mult[i] * val
                end
            end
        end
    end
    h_T = Vector{T}(undef, length(f.h_buf))
    if f.has_driven_rxs
        if !f.has_het_inf && K === Nothing
            f.driven_h_eval.eval!(h_T, uc_T, tau)
        else
            f.driven_h_eval.eval!(h_T, uc_T, tau)
            h_alt = Vector{T}(undef, length(f.h_buf))
            need_eff = any(==(-1), f.het_rx_mode)
            need_base = any(>(0), f.het_rx_mode)
            if need_base
                f.driven_het_base_eval.eval!(h_alt, uc_T, tau)
            end
            # R24-H14: Apply u_eff_exp scaling in generic Dual _CalTimeRHS
            ue_full = if f.u_eff_exp !== nothing && (need_eff || f.driven_het_base_eval.eval! isa _DualHetBaseEval)
                T[f.u_eff_exp[i] == 0 ? ue_T[i] : _safe_ldexp_scale(ue_T[i], f.u_eff_exp[i]) for i in 1:n_sp]
            else
                ue_T
            end
            h_eff = need_eff ? (hv = Vector{T}(undef, length(f.h_buf)); f.driven_h_eval.eval!(hv, ue_full, tau); hv) : h_alt
            @inbounds for k in eachindex(f.het_rx_mode)
                m = f.het_rx_mode[k]
                if m > 0
                    em = f.u_eff_exp === nothing ? 0 : f.u_eff_exp[m]
                    prod_km = h_alt[k] * ue_T[m]
                    h_T[k] = em == 0 ? prod_km : _safe_ldexp_scale(prod_km, em)
                elseif m == -1
                    h_T[k] = h_eff[k]
                end
            end
            if f.driven_het_base_eval.eval! isa _DualHetBaseEval
                _eval_dual_het_entries!(f.driven_het_base_eval.eval!, h_T, uc_T, ue_full, tau)
            end
        end
    end
    hm = (CF !== Nothing) ? f.cflow.hazard_multiplier : nothing
    xc_v = @view(y[1:n_xc])
    ue_hm = if f.u_eff_exp !== nothing && (f.has_het_inf || K !== Nothing)
        T[f.u_eff_exp[i] == 0 ? ue_T[i] : _safe_ldexp_scale(ue_T[i], f.u_eff_exp[i]) for i in 1:n_sp]
    else
        ue_T
    end
    xd_hm = (f.has_het_inf || K !== Nothing) ? ue_hm : f.u
    ovs = f.ov_scale
    @inbounds for g in 1:nG
        if f.u[f.groups[g].src_sp] == 0
            dy[n_xc + g] = zero(T)
            continue
        end
        s = zero(T)
        for p_idx in f.grp_rx_pos[g]
            hv = h_T[p_idx]
            if hv > zero(T)
                s += hv
            end
        end
        if hm !== nothing && s > zero(T)
            mv = _eval_flow_hm_scaled(hm, xc_v, uc_T, ue_T, f.u, f.u_eff_exp, g, tau, f.has_het_inf, K !== Nothing)
            s = mv > zero(T) ? s * mv : zero(T)
        end
        dy[n_xc + g] = (ovs !== nothing && ovs[g] != 1.0) ? (s * convert(T, ovs[g])) : s
    end
    if f.has_entries
        er_T = Vector{T}(undef, nE)
        f.entry_eval.eval!(er_T, uc_T, tau)
        @inbounds for e in 1:nE
            ev_r = er_T[e]
            dy[n_xc + nG + e] = ev_r > zero(T) ? ev_r : zero(T)
        end
    end
    return nothing
end

@inline function _eval_kernel_tuple_gen(ci::Int, age, sp_idxs::NTuple{N, Int}, fns::Tuple) where {N}
    @inbounds for j in 1:N
        if sp_idxs[j] == ci
            return fns[j](age)
        end
    end
    return zero(age)
end

struct _CalTimeStop
    n_xc::Int
    nG::Int
    nE::Int
    rem_Q::Vector{Float64}
    rem_E::Vector{Float64}
end

@inline function (s::_CalTimeStop)(y::AbstractVector, ::Real)
    n_xc = s.n_xc
    nG = s.nG
    m = convert(eltype(y), -Inf)
    @inbounds for g in 1:nG
        rq = s.rem_Q[g]
        if isfinite(rq)
            yg = y[n_xc + g]
            v = rq == 0.0 ? (yg > zero(yg) ? yg : convert(eltype(y), -1.0)) : (yg / rq - one(yg))
            if v > m
                m = v
            end
        end
    end
    @inbounds for e in 1:s.nE
        re = s.rem_E[e]
        if isfinite(re)
            ye = y[n_xc + nG + e]
            v = re == 0.0 ? (ye > zero(ye) ? ye : convert(eltype(y), -1.0)) : (ye / re - one(ye))
            if v > m
                m = v
            end
        end
    end
    return m
end

struct _CHVRHS{FH, FB, FE, CF, K, AM}
    t0_cal::Float64
    t_limit::Float64
    n_xc::Int
    thresh_gids::Vector{Int}
    pr_eff::Float64
    ε_floor::Float64
    dxc_buf::Vector{Float64}
    gh_tmp::Vector{Float64}
    er_tmp::Vector{Float64}
    h_buf::Vector{Float64}
    h_alt_buf::Vector{Float64}
    u_counts::Vector{Float64}
    u_eff::Vector{Float64}
    u::Vector{Int}
    driven_h_eval::_CompiledHazards{FH}
    driven_het_base_eval::_CompiledHazards{FB}
    het_rx_mode::Vector{Int}
    entry_eval::_CompiledHazards{FE}
    cflow::CF
    groups::Vector{_DrivenExitGroup}
    grp_rx_pos::Vector{Vector{Int}}
    has_driven_rxs::Bool
    has_entries::Bool
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}}
    has_het_inf::Bool
    kernel_vec::K
    active_inf_pool::AM
    u_eff_exp::Union{Nothing, Vector{Int}}
    ov_scale::Union{Nothing, Vector{Float64}}
end

# 28-argument compatibility constructor defaulting `ov_scale = nothing`
_CHVRHS(t0_cal::Float64, t_limit::Float64, n_xc::Int, thresh_gids::Vector{Int}, pr_eff::Float64, ε_floor::Float64,
        dxc_buf::Vector{Float64}, gh_tmp::Vector{Float64}, er_tmp::Vector{Float64},
        h_buf::Vector{Float64}, h_alt_buf::Vector{Float64}, u_counts::Vector{Float64},
        u_eff::Vector{Float64}, u::Vector{Int},
        driven_h_eval::_CompiledHazards{FH}, driven_het_base_eval::_CompiledHazards{FB},
        het_rx_mode::Vector{Int}, entry_eval::_CompiledHazards{FE},
        cflow::CF, groups::Vector{_DrivenExitGroup}, grp_rx_pos::Vector{Vector{Int}},
        has_driven_rxs::Bool, has_entries::Bool,
        inf_dists::Vector{Union{Nothing, UnivariateDistribution}}, has_het_inf::Bool,
        kernel_vec::K, active_inf_pool::AM, u_eff_exp::Union{Nothing, Vector{Int}}) where {FH, FB, FE, CF, K, AM} =
    _CHVRHS(t0_cal, t_limit, n_xc, thresh_gids, pr_eff, ε_floor, dxc_buf, gh_tmp, er_tmp, h_buf, h_alt_buf,
            u_counts, u_eff, u, driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
            cflow, groups, grp_rx_pos, has_driven_rxs, has_entries, inf_dists, has_het_inf,
            kernel_vec, active_inf_pool, u_eff_exp, nothing)

# 27-argument compatibility constructor defaulting `u_eff_exp = nothing`
_CHVRHS(t0_cal::Float64, t_limit::Float64, n_xc::Int, thresh_gids::Vector{Int}, pr_eff::Float64, ε_floor::Float64,
        dxc_buf::Vector{Float64}, gh_tmp::Vector{Float64}, er_tmp::Vector{Float64},
        h_buf::Vector{Float64}, h_alt_buf::Vector{Float64}, u_counts::Vector{Float64},
        u_eff::Vector{Float64}, u::Vector{Int},
        driven_h_eval::_CompiledHazards{FH}, driven_het_base_eval::_CompiledHazards{FB},
        het_rx_mode::Vector{Int}, entry_eval::_CompiledHazards{FE},
        cflow::CF, groups::Vector{_DrivenExitGroup}, grp_rx_pos::Vector{Vector{Int}},
        has_driven_rxs::Bool, has_entries::Bool,
        inf_dists::Vector{Union{Nothing, UnivariateDistribution}}, has_het_inf::Bool,
        kernel_vec::K, active_inf_pool::AM) where {FH, FB, FE, CF, K, AM} =
    _CHVRHS(t0_cal, t_limit, n_xc, thresh_gids, pr_eff, ε_floor, dxc_buf, gh_tmp, er_tmp, h_buf, h_alt_buf,
            u_counts, u_eff, u, driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
            cflow, groups, grp_rx_pos, has_driven_rxs, has_entries, inf_dists, has_het_inf,
            kernel_vec, active_inf_pool, nothing)

# 26-argument compatibility constructor defaulting `t_limit = Inf`
_CHVRHS(t0_cal::Float64, n_xc::Int, thresh_gids::Vector{Int}, pr_eff::Float64, ε_floor::Float64,
        dxc_buf::Vector{Float64}, gh_tmp::Vector{Float64}, er_tmp::Vector{Float64},
        h_buf::Vector{Float64}, h_alt_buf::Vector{Float64}, u_counts::Vector{Float64},
        u_eff::Vector{Float64}, u::Vector{Int},
        driven_h_eval::_CompiledHazards{FH}, driven_het_base_eval::_CompiledHazards{FB},
        het_rx_mode::Vector{Int}, entry_eval::_CompiledHazards{FE},
        cflow::CF, groups::Vector{_DrivenExitGroup}, grp_rx_pos::Vector{Vector{Int}},
        has_driven_rxs::Bool, has_entries::Bool,
        inf_dists::Vector{Union{Nothing, UnivariateDistribution}}, has_het_inf::Bool,
        kernel_vec::K, active_inf_pool::AM) where {FH, FB, FE, CF, K, AM} =
    _CHVRHS(t0_cal, Inf, n_xc, thresh_gids, pr_eff, ε_floor, dxc_buf, gh_tmp, er_tmp, h_buf, h_alt_buf,
            u_counts, u_eff, u, driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
            cflow, groups, grp_rx_pos, has_driven_rxs, has_entries, inf_dists, has_het_inf,
            kernel_vec, active_inf_pool, nothing)

# 25-argument compatibility constructor defaulting `t0_cal = 0.0, t_limit = Inf`
_CHVRHS(n_xc::Int, thresh_gids::Vector{Int}, pr_eff::Float64, ε_floor::Float64,
        dxc_buf::Vector{Float64}, gh_tmp::Vector{Float64}, er_tmp::Vector{Float64},
        h_buf::Vector{Float64}, h_alt_buf::Vector{Float64}, u_counts::Vector{Float64},
        u_eff::Vector{Float64}, u::Vector{Int},
        driven_h_eval::_CompiledHazards{FH}, driven_het_base_eval::_CompiledHazards{FB},
        het_rx_mode::Vector{Int}, entry_eval::_CompiledHazards{FE},
        cflow::CF, groups::Vector{_DrivenExitGroup}, grp_rx_pos::Vector{Vector{Int}},
        has_driven_rxs::Bool, has_entries::Bool,
        inf_dists::Vector{Union{Nothing, UnivariateDistribution}}, has_het_inf::Bool,
        kernel_vec::K, active_inf_pool::AM) where {FH, FB, FE, CF, K, AM} =
    _CHVRHS(0.0, Inf, n_xc, thresh_gids, pr_eff, ε_floor, dxc_buf, gh_tmp, er_tmp, h_buf, h_alt_buf,
            u_counts, u_eff, u, driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
            cflow, groups, grp_rx_pos, has_driven_rxs, has_entries, inf_dists, has_het_inf,
            kernel_vec, active_inf_pool, nothing)

function (f::_CHVRHS{FH, FB, FE, CF, K, AM})(dy::Vector{Float64}, y::Vector{Float64}, ::Float64) where {FH, FB, FE, CF, K, AM}
    t_cal = clamp(f.t0_cal + y[1], f.t0_cal, f.t_limit)
    n_xc = f.n_xc
    xc_v = @view(y[2:(1 + n_xc)])
    _eval_hybrid_hazards!(f.gh_tmp, f.er_tmp, f.h_buf, f.h_alt_buf, f.u_counts, f.u_eff, f.u,
                          xc_v, t_cal,
                          f.driven_h_eval, f.driven_het_base_eval, f.het_rx_mode, f.entry_eval,
                          f.cflow, f.groups, f.grp_rx_pos, f.has_driven_rxs, f.has_entries,
                          f.inf_dists, f.has_het_inf, f.kernel_vec, f.active_inf_pool, f.u_eff_exp;
                          trial_stage = true)
    λ_tot = _total_hybrid_rate(f.u, f.groups, f.gh_tmp, f.er_tmp, f.pr_eff)
    λ_safe = λ_tot > f.ε_floor ? λ_tot : f.ε_floor
    inv_λ = 1.0 / λ_safe
    dy[1] = inv_λ
    if CF !== Nothing && n_xc > 0
        f.cflow.f!(f.dxc_buf, xc_v, f.u, t_cal)
        @inbounds for i in 1:n_xc
            dy[1 + i] = f.dxc_buf[i] * inv_λ
        end
    end
    nG = length(f.groups)
    ovs = f.ov_scale
    if length(dy) >= 1 + n_xc + nG
        @inbounds for g in 1:nG
            r_g = f.gh_tmp[g] * inv_λ
            dy[1 + n_xc + g] = (ovs !== nothing && ovs[g] != 1.0) ? _lr_safe_prod2(r_g, ovs[g]) : r_g
        end
    elseif !isempty(f.thresh_gids) && length(dy) >= 1 + n_xc + length(f.thresh_gids)
        @inbounds for k in eachindex(f.thresh_gids)
            gk = f.thresh_gids[k]
            r_g = f.gh_tmp[gk] * inv_λ
            dy[1 + n_xc + k] = (ovs !== nothing && ovs[gk] != 1.0) ? _lr_safe_prod2(r_g, ovs[gk]) : r_g
        end
    end
    return nothing
end

function (f::_CHVRHS{FH, FB, FE, CF, K, AM})(dy::AbstractVector, y::AbstractVector, ::Real) where {FH, FB, FE, CF, K, AM}
    t_raw = f.t0_cal + y[1]
    t_p = _primal_f64(t_raw)
    t_cal = t_p < f.t0_cal ? convert(typeof(t_raw), f.t0_cal) :
            (t_p > f.t_limit ? convert(typeof(t_raw), f.t_limit) : t_raw)
    n_xc = f.n_xc
    xc_v = @view(y[2:(1 + n_xc)])
    T = promote_type(eltype(dy), eltype(y), Float64)
    n_sp = length(f.u)
    nG = length(f.groups)
    nE = length(f.er_tmp)
    uc_T = Vector{T}(undef, n_sp)
    ue_T = Vector{T}(undef, n_sp)
    @inbounds for i in 1:n_sp
        fv = T(f.u[i])
        uc_T[i] = fv
        ue_T[i] = (f.has_het_inf && f.inf_dists[i] !== nothing) ? T(f.u_eff[i]) : fv
    end
    if K !== Nothing && f.active_inf_pool !== nothing
        kt = f.kernel_vec
        if kt isa _KernelTable
            @inbounds for i in 1:n_sp
                kt.has_kernel[i] && (ue_T[i] = zero(T))
            end
            ap = f.active_inf_pool
            @inbounds for i in eachindex(ap.comp_idx)
                ci = ap.comp_idx[i]
                kt.has_kernel[ci] || continue
                age = (t_cal - ap.enter_time[i]) + ap.initial_age[i]
                if age < zero(T)
                    age = zero(T)
                end
                val = _eval_kernel_tuple_gen(ci, age, kt.sp_idxs, kt.fns)
                if val > zero(T)
                    ue_T[ci] += ap.inf_mult[i] * val
                end
            end
        elseif kt isa Vector{Any}
            @inbounds for i in 1:n_sp
                kt[i] !== nothing && (ue_T[i] = zero(T))
            end
            ap = f.active_inf_pool
            @inbounds for i in eachindex(ap.comp_idx)
                ci = ap.comp_idx[i]
                kfn = kt[ci]
                kfn === nothing && continue
                age = (t_cal - ap.enter_time[i]) + ap.initial_age[i]
                if age < zero(T)
                    age = zero(T)
                end
                val = kfn(age)
                if val > zero(T)
                    ue_T[ci] += ap.inf_mult[i] * val
                end
            end
        end
    end
    h_T = Vector{T}(undef, length(f.h_buf))
    if f.has_driven_rxs
        if !f.has_het_inf && K === Nothing
            f.driven_h_eval.eval!(h_T, uc_T, t_cal)
        else
            f.driven_h_eval.eval!(h_T, uc_T, t_cal)
            h_alt = Vector{T}(undef, length(f.h_buf))
            need_eff = any(==(-1), f.het_rx_mode)
            need_base = any(>(0), f.het_rx_mode)
            if need_base
                f.driven_het_base_eval.eval!(h_alt, uc_T, t_cal)
            end
            # R24-H14: Apply u_eff_exp scaling in generic Dual _CHVRHS
            ue_full = if f.u_eff_exp !== nothing && (need_eff || f.driven_het_base_eval.eval! isa _DualHetBaseEval)
                T[f.u_eff_exp[i] == 0 ? ue_T[i] : _safe_ldexp_scale(ue_T[i], f.u_eff_exp[i]) for i in 1:n_sp]
            else
                ue_T
            end
            h_eff = need_eff ? (hv = Vector{T}(undef, length(f.h_buf)); f.driven_h_eval.eval!(hv, ue_full, t_cal); hv) : h_alt
            @inbounds for k in eachindex(f.het_rx_mode)
                m = f.het_rx_mode[k]
                if m > 0
                    em = f.u_eff_exp === nothing ? 0 : f.u_eff_exp[m]
                    prod_km = h_alt[k] * ue_T[m]
                    h_T[k] = em == 0 ? prod_km : _safe_ldexp_scale(prod_km, em)
                elseif m == -1
                    h_T[k] = h_eff[k]
                end
            end
            if f.driven_het_base_eval.eval! isa _DualHetBaseEval
                _eval_dual_het_entries!(f.driven_het_base_eval.eval!, h_T, uc_T, ue_full, t_cal)
            end
        end
    end
    hm = (CF !== Nothing) ? f.cflow.hazard_multiplier : nothing
    ue_hm = if f.u_eff_exp !== nothing && (f.has_het_inf || K !== Nothing)
        T[f.u_eff_exp[i] == 0 ? ue_T[i] : _safe_ldexp_scale(ue_T[i], f.u_eff_exp[i]) for i in 1:n_sp]
    else
        ue_T
    end
    xd_hm = (f.has_het_inf || K !== Nothing) ? ue_hm : f.u
    gh_T = Vector{T}(undef, nG)
    @inbounds for g in 1:nG
        if f.u[f.groups[g].src_sp] == 0
            gh_T[g] = zero(T)
            continue
        end
        s = zero(T)
        for p_idx in f.grp_rx_pos[g]
            hv = h_T[p_idx]
            if hv > zero(T)
                s += hv
            end
        end
        if hm !== nothing && s > zero(T)
            mv = _eval_flow_hm_scaled(hm, xc_v, uc_T, ue_T, f.u, f.u_eff_exp, g, t_cal, f.has_het_inf, K !== Nothing)
            s = mv > zero(T) ? s * mv : zero(T)
        end
        gh_T[g] = s
    end
    λ_tot = T(f.pr_eff)
    @inbounds for g in 1:nG
        if f.groups[g].threshold_dist === nothing
            λ_tot += f.u[f.groups[g].src_sp] * gh_T[g]
        end
    end
    if f.has_entries
        er_T = Vector{T}(undef, nE)
        f.entry_eval.eval!(er_T, uc_T, t_cal)
        @inbounds for e in 1:nE
            ev_r = er_T[e]
            if ev_r > zero(T)
                λ_tot += ev_r
            end
        end
    end
    λ_safe = λ_tot > f.ε_floor ? λ_tot : T(f.ε_floor)
    inv_λ = inv(λ_safe)
    dy[1] = inv_λ
    if CF !== Nothing && n_xc > 0
        dxc = Vector{T}(undef, n_xc)
        f.cflow.f!(dxc, xc_v, f.u, t_cal)
        @inbounds for i in 1:n_xc
            dy[1 + i] = dxc[i] * inv_λ
        end
    end
    ovs = f.ov_scale
    if length(dy) >= 1 + n_xc + nG
        @inbounds for g in 1:nG
            r_g = gh_T[g] * inv_λ
            dy[1 + n_xc + g] = (ovs !== nothing && ovs[g] != 1.0) ? (r_g * ovs[g]) : r_g
        end
    elseif !isempty(f.thresh_gids) && length(dy) >= 1 + n_xc + length(f.thresh_gids)
        @inbounds for k in eachindex(f.thresh_gids)
            gk = f.thresh_gids[k]
            r_g = gh_T[gk] * inv_λ
            dy[1 + n_xc + k] = (ovs !== nothing && ovs[gk] != 1.0) ? (r_g * ovs[gk]) : r_g
        end
    end
    return nothing
end

struct _CHVStop
    t_limit::Float64
    n_xc::Int
    thresh_gids::Vector{Int}
    rem_Q::Vector{Float64}
end

@inline function (s::_CHVStop)(y::AbstractVector, ::Real)
    m = if !isfinite(s.t_limit)
        convert(eltype(y), -1.0)
    elseif s.t_limit != 0.0
        (y[1] - s.t_limit) / abs(s.t_limit)
    else
        y[1]
    end
    if !isempty(s.thresh_gids)
        off = 1 + s.n_xc
        @inbounds for k in eachindex(s.thresh_gids)
            gk = s.thresh_gids[k]
            rq = s.rem_Q[gk]
            if isfinite(rq)
                yg = y[off + gk]
                v = rq == 0.0 ? (yg > zero(yg) ? yg : convert(eltype(y), -1.0)) : (yg / rq - one(yg))
                if v > m
                    m = v
                end
            end
        end
    end
    return m
end

struct _ThinningXCRHS{CF}
    cflow::CF
    u::Vector{Int}
end

@inline (f::_ThinningXCRHS)(dy::AbstractVector, y::AbstractVector, tau::Real) =
    (f.cflow.f!(dy, y, f.u, tau); nothing)

@inline function _total_hybrid_rate(u::Vector{Int}, groups::Vector{_DrivenExitGroup},
                                    gh::Vector{Float64}, er::Vector{Float64}, pr::Float64)::Float64
    tot = pr
    @inbounds for g in eachindex(groups)
        grp = groups[g]
        if grp.threshold_dist === nothing
            tot += Float64(u[grp.src_sp]) * gh[g]
        end
    end
    @inbounds for e in eachindex(er)
        tot += er[e]
    end
    return tot
end

function _step_calendar_time!(
    inv_alg::CalendarTimeInversion{A},
    ws::_DOPRI5Workspace,
    y0::Vector{Float64},
    rem_Q::Vector{Float64},
    rem_E::Vector{Float64},
    dxc_buf::Vector{Float64},
    xc::Vector{Float64},
    Λ::Vector{Float64},
    entry_residuals::Vector{Float64},
    pools::Vector{_DrivenClassPool},
    t::Float64,
    t_limit::Float64,
    gh_tmp::Vector{Float64},
    er_tmp::Vector{Float64},
    h_buf::Vector{Float64},
    h_alt_buf::Vector{Float64},
    u_counts::Vector{Float64},
    u_eff::Vector{Float64},
    u::Vector{Int},
    driven_h_eval::_CompiledHazards{FH},
    driven_het_base_eval::_CompiledHazards{FB},
    het_rx_mode::Vector{Int},
    entry_eval::_CompiledHazards{FE},
    cflow::CF,
    groups::Vector{_DrivenExitGroup},
    grp_rx_pos::Vector{Vector{Int}},
    has_driven_rxs::Bool,
    has_entries::Bool,
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    kernel_vec::K,
    active_inf_pool::AM,
    u_eff_exp::Union{Nothing, Vector{Int}} = nothing,
    Λ_val::Union{Nothing, Vector{Float64}} = nothing,
    Λ_exp::Union{Nothing, Vector{Int}} = nothing,
    has_time_dep::Bool = true,
    h_exp::Union{Nothing, Vector{Int}} = nothing,
    gh_exp::Union{Nothing, Vector{Int}} = nothing,
    total_Λ::Union{Nothing, Vector{Float64}} = nothing,
    st::Any = nothing
) where {A, FH, FB, FE, CF, K, AM}
    n_xc = length(xc)
    nG = length(groups)
    nE = length(entry_residuals)

    # R24-H10: Support overflowed positive susceptibility (e / α == Inf) via dose-scaled ODE channels
    ov_scale = ones(Float64, nG)
    group_is_ov = falses(nG)
    any_ov_scale = false
    has_zero_rem = false
    @inbounds for g in 1:nG
        grp = groups[g]
        pool_g = pools[grp.class_idx]
        q_next = _peek_group_threshold(pool_g, grp.group_local)
        rq = isfinite(q_next) ? max(0.0, q_next - Λ[g]) : Inf
        if !isempty(pool_g.overflow_heaps)
            ag_ov, e_ov, α_ov = _peek_overflow_agent(pool_g, grp.group_local)
            if ag_ov != 0
                acc_dose = (Λ_val !== nothing && Λ_exp !== nothing && Λ_val[g] > 0.0) ?
                           _fs_safe_prod3_exp(α_ov, Λ_val[g], 1.0, Λ_exp[g]) :
                           _lr_safe_prod2(α_ov, Λ[g])
                e_rem = max(0.0, e_ov - acc_dose)
                ov_earlier = !isfinite(rq) || e_rem == 0.0 ||
                             (rq > 0.0 && (log(e_rem) - log(α_ov)) < log(rq))
                if ov_earlier
                    rq = e_rem
                    ov_scale[g] = α_ov
                    group_is_ov[g] = true
                    any_ov_scale = true
                end
            end
        end
        rem_Q[g] = rq
        rq == 0.0 && (has_zero_rem = true)
    end
    # R26-M26: Exact analytical mantissa-exponent crossing for piecewise-constant overflowing/underflowing hazards
    if CF === Nothing && !has_time_dep && K === Nothing && has_het_inf && h_exp !== nothing && gh_exp !== nothing
        _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t,
                              driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                              cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                              inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp;
                              h_exp = h_exp, gh_exp = gh_exp)
        if has_zero_rem
            @inbounds for g in 1:nG
                if rem_Q[g] == 0.0 && gh_tmp[g] > 0.0
                    return (t_cross = t, event_kind = :driven, g_star = g, e_star = 0, g_star_is_ov = group_is_ov[g])
                end
            end
        end
        if any(!=(0), gh_exp)
            span = t_limit - t
            dt_best = span
            ev_kind = :limit
            g_win = 0
            e_win = 0
            @inbounds for g in 1:nG
                hg = gh_tmp[g]
                rq = rem_Q[g]
                (hg > 0.0 && isfinite(rq)) || continue
                dt_g = if rq == 0.0
                    0.0
                elseif group_is_ov[g]
                    dv, de = _lr_me_mul(hg, gh_exp[g], ov_scale[g], 0)
                    _lr_me_div_rate(rq, dv, de)
                else
                    _lr_me_div_rate(rq, hg, gh_exp[g])
                end
                if dt_g < dt_best || (dt_g == dt_best && ev_kind === :limit)
                    dt_best = dt_g
                    ev_kind = :driven
                    g_win = g
                    e_win = 0
                end
            end
            @inbounds for e in 1:nE
                re = entry_residuals[e]
                rk = er_tmp[e]
                (rk > 0.0 && isfinite(re)) || continue
                dt_e = re / rk
                if dt_e < dt_best || (dt_e == dt_best && ev_kind === :limit)
                    dt_best = dt_e
                    ev_kind = :entry
                    e_win = e
                    g_win = 0
                end
            end
            dt_adv = min(max(0.0, dt_best), span)
            t_cross_pc = ev_kind === :limit ? t_limit : min(t_limit, t + dt_adv)
            if dt_adv > 0.0
                @inbounds for g in 1:nG
                    hg = gh_tmp[g]
                    if hg > 0.0
                        iv, ie = _lr_me_mul(hg, gh_exp[g], dt_adv, 0)
                        if Λ_val !== nothing && Λ_exp !== nothing
                            Λ_val[g], Λ_exp[g] = _lr_me_add(Λ_val[g], Λ_exp[g], iv, ie)
                            Λ[g] = _lr_me_to_f64(Λ_val[g], Λ_exp[g])
                        else
                            Λ[g] += _lr_me_to_f64(iv, ie)
                        end
                    end
                end
                @inbounds for e in 1:nE
                    val = entry_residuals[e] - er_tmp[e] * dt_adv
                    entry_residuals[e] = val > 0.0 ? val : 0.0
                end
            end
            if ev_kind === :driven && g_win > 0 && !group_is_ov[g_win]
                grp_w = groups[g_win]
                q_w = _peek_group_threshold(pools[grp_w.class_idx], grp_w.group_local)
                if isfinite(q_w) && Λ[g_win] < q_w
                    Λ[g_win] = q_w
                    if Λ_val !== nothing && Λ_exp !== nothing
                        Λ_val[g_win], Λ_exp[g_win] = _lr_me_norm(q_w, 0)
                    end
                end
            end
            g_win_is_ov = (ev_kind === :driven && g_win > 0) ? group_is_ov[g_win] : false
            @inbounds for g in 1:nG
                if !isfinite(Λ[g])
                    grp_ov = groups[g]
                    _rebase_pool_group!(pools[grp_ov.class_idx], grp_ov.group_local, g, Λ, total_Λ, Λ_val, Λ_exp)
                    st !== nothing && (st.rebase_count += 1)
                end
            end
            return (t_cross = t_cross_pc, event_kind = ev_kind, g_star = g_win, e_star = e_win, g_star_is_ov = g_win_is_ov)
        end
    elseif has_zero_rem
        _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t,
                              driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                              cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                              inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp;
                              h_exp = h_exp, gh_exp = gh_exp)
        @inbounds for g in 1:nG
            if rem_Q[g] == 0.0 && gh_tmp[g] > 0.0
                return (t_cross = t, event_kind = :driven, g_star = g, e_star = 0, g_star_is_ov = group_is_ov[g])
            end
        end
    end
    @inbounds for e in 1:nE
        rem_E[e] = entry_residuals[e]
    end
    @inbounds for i in 1:n_xc
        y0[i] = xc[i]
    end
    @inbounds for i in (n_xc + 1):(n_xc + nG + nE)
        y0[i] = 0.0
    end

    aug_rhs! = _CalTimeRHS(
        n_xc, nG, nE, dxc_buf, gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u,
        driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
        cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
        inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp,
        any_ov_scale ? ov_scale : nothing
    )
    stop_fn = _CalTimeStop(n_xc, nG, nE, rem_Q, rem_E)

    res_ode = _integrate_ode_step!(ws, aug_rhs!, y0, t, t_limit, inv_alg.ode_alg,
                                   inv_alg.abstol, inv_alg.reltol; stop_cond = stop_fn)
    t_cross = res_ode.t
    y_end = res_ode.y
    if res_ode.status === :failed
        _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u,
                              n_xc > 0 ? @view(y_end[1:n_xc]) : xc, t_cross,
                              driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                              cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                              inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp; trial_stage = false)
        return (t_cross = t_cross, event_kind = :failed, g_star = 0, e_star = 0, g_star_is_ov = false)
    end
    if n_xc > 0
        @inbounds for i in 1:n_xc
            xc[i] = y_end[i]
        end
    end
    @inbounds for g in 1:nG
        yg = y_end[n_xc + g]
        if yg > 0.0
            if group_is_ov[g]
                my, ey = frexp(yg); mα, eα = frexp(ov_scale[g])
                if Λ_val !== nothing && Λ_exp !== nothing
                    Λ_val[g], Λ_exp[g] = _lr_me_add(Λ_val[g], Λ_exp[g], my / mα, ey - eα)
                    Λ[g] = _lr_me_to_f64(Λ_val[g], Λ_exp[g])
                else
                    Λ[g] += ldexp(my / mα, ey - eα)
                end
            else
                Λ[g] += yg
                if Λ_val !== nothing && Λ_exp !== nothing
                    Λ_val[g], Λ_exp[g] = _lr_me_add(Λ_val[g], Λ_exp[g], yg, 0)
                end
            end
        end
    end
    @inbounds for e in 1:nE
        val = entry_residuals[e] - y_end[n_xc + nG + e]
        entry_residuals[e] = val > 0.0 ? val : 0.0
    end

    event_kind = :limit
    g_star = 0
    e_star = 0
    if res_ode.hit
        best_val = -Inf
        @inbounds for g in 1:nG
            rq = rem_Q[g]
            if isfinite(rq)
                yg = y_end[n_xc + g]
                yg > 0.0 || continue
                v = rq == 0.0 ? Inf : (yg / rq - 1.0)
                if v > best_val
                    best_val = v
                    event_kind = :driven
                    g_star = g
                    e_star = 0
                end
            end
        end
        @inbounds for e in 1:nE
            re = rem_E[e]
            if isfinite(re)
                ye = y_end[n_xc + nG + e]
                ye > 0.0 || continue
                v = re == 0.0 ? Inf : (ye / re - 1.0)
                if v > best_val
                    best_val = v
                    event_kind = :entry
                    e_star = e
                    g_star = 0
                end
            end
        end
    elseif t_cross == t_limit
        # R24-M1: Cap 64*eps(rq) at max(reltol, 1e-9)*rq so subnormal rq never snaps at half exposure!
        best_ratio = -Inf
        @inbounds for g in 1:nG
            rq = rem_Q[g]
            if isfinite(rq) && rq > 0.0
                yg = y_end[n_xc + g]
                yg > 0.0 || continue
                tol_g = min(max(inv_alg.reltol, 1e-9) * rq, max(inv_alg.reltol * rq, 64.0 * eps(rq)))
                v = yg - rq
                if v >= -tol_g && (v / rq) > best_ratio
                    best_ratio = v / rq
                    event_kind = :driven
                    g_star = g
                    e_star = 0
                end
            end
        end
        @inbounds for e in 1:nE
            re = rem_E[e]
            if isfinite(re) && re > 0.0
                ye = y_end[n_xc + nG + e]
                ye > 0.0 || continue
                tol_e = min(max(inv_alg.reltol, 1e-9) * re, max(inv_alg.reltol * re, 64.0 * eps(re)))
                v = ye - re
                if v >= -tol_e && (v / re) > best_ratio
                    best_ratio = v / re
                    event_kind = :entry
                    e_star = e
                    g_star = 0
                end
            end
        end
        if event_kind === :driven && g_star > 0 && !group_is_ov[g_star]
            grp_s = groups[g_star]
            q_s = _peek_group_threshold(pools[grp_s.class_idx], grp_s.group_local)
            if isfinite(q_s) && Λ[g_star] < q_s
                Λ[g_star] = q_s
                if Λ_val !== nothing && Λ_exp !== nothing
                    Λ_val[g_star], Λ_exp[g_star] = _lr_me_norm(q_s, 0)
                end
            end
        end
    end
    g_star_is_ov = (event_kind === :driven && g_star > 0) ? group_is_ov[g_star] : false
    @inbounds for g in 1:nG
        if !isfinite(Λ[g])
            grp_ov = groups[g]
            _rebase_pool_group!(pools[grp_ov.class_idx], grp_ov.group_local, g, Λ, total_Λ, Λ_val, Λ_exp)
            st !== nothing && (st.rebase_count += 1)
        end
    end
    return (t_cross = t_cross, event_kind = event_kind, g_star = g_star, e_star = e_star, g_star_is_ov = g_star_is_ov)
end

function _step_chv!(
    inv_alg::CHVInversion{A},
    ws::_DOPRI5Workspace,
    y0::Vector{Float64},
    rem_Q::Vector{Float64},
    thresh_gids::Vector{Int},
    dxc_buf::Vector{Float64},
    xc::Vector{Float64},
    Λ::Vector{Float64},
    pools::Vector{_DrivenClassPool},
    t::Float64,
    t_limit::Float64,
    chv_budget::Float64,
    chv_budget_seq::Int,
    null_draw_seq::Int,
    noise::AbstractSellkeNoise,
    gh_tmp::Vector{Float64},
    er_tmp::Vector{Float64},
    h_buf::Vector{Float64},
    h_alt_buf::Vector{Float64},
    u_counts::Vector{Float64},
    u_eff::Vector{Float64},
    u::Vector{Int},
    driven_h_eval::_CompiledHazards{FH},
    driven_het_base_eval::_CompiledHazards{FB},
    het_rx_mode::Vector{Int},
    entry_eval::_CompiledHazards{FE},
    cflow::CF,
    groups::Vector{_DrivenExitGroup},
    grp_rx_pos::Vector{Vector{Int}},
    has_driven_rxs::Bool,
    has_entries::Bool,
    has_time_dep::Bool,
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    kernel_vec::K,
    active_inf_pool::AM,
    u_eff_exp::Union{Nothing, Vector{Int}} = nothing,
    Λ_val::Union{Nothing, Vector{Float64}} = nothing,
    Λ_exp::Union{Nothing, Vector{Int}} = nothing,
    t_phys_limit::Float64 = t_limit,
    st_chv = nothing,
    total_Λ::Union{Nothing, Vector{Float64}} = nothing,
    h_exp_buf::Union{Nothing, Vector{Int}} = nothing,
    gh_exp_buf::Union{Nothing, Vector{Int}} = nothing
) where {A, FH, FB, FE, CF, K, AM}
    n_xc = length(xc)
    nG = length(groups)
    nE = length(er_tmp)
    n_th = length(thresh_gids)
    pr = inv_alg.phantom_rate

    _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t,
                          driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                          cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                          inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp)
    λ0 = _total_hybrid_rate(u, groups, gh_tmp, er_tmp, pr)

    # Zero-rate fast path ONLY when hazard is provably time-invariant zero on [t, t_limit]
    if λ0 <= 0.0 && pr == 0.0 && CF === Nothing && !has_time_dep && K === Nothing && n_th == 0
        return (t_cross = t_limit, event_kind = :limit, g_star = 0, e_star = 0, g_star_is_ov = false,
                chv_budget = chv_budget, chv_budget_seq = chv_budget_seq,
                null_draw_seq = null_draw_seq)
    end

    # R25-M9 / R26-M27: Exact dynamic phantom-rate regularization on time-varying/kernel/PDMP/threshold hazards,
    # keyed to physical horizon `t_phys_limit` and preserved across output-only `saveat` stops.
    pr_eff = pr
    if pr_eff == 0.0 && (has_time_dep || K !== Nothing || CF !== Nothing || n_th > 0)
        if st_chv !== nothing && st_chv.chv_pr_active
            pr_eff = st_chv.chv_pr_eff
        else
            span_t = max(1e-6, t_phys_limit - t)
            pr_eff = λ0 <= 1e-12 ? max(1e-2, 1.0 / max(1.0, span_t)) : clamp(1.0 / span_t, 1e-6, 1.0)
            if st_chv !== nothing
                st_chv.chv_pr_active = true
                st_chv.chv_pr_eff = pr_eff
            end
        end
    end

    y0[1] = 0.0
    if n_xc > 0
        @inbounds for i in 1:n_xc
            y0[1 + i] = xc[i]
        end
    end
    @inbounds for g in 1:nG
        y0[1 + n_xc + g] = 0.0
    end
    ov_scale = ones(Float64, nG)
    group_is_ov = falses(nG)
    any_ov_scale = false
    if n_th > 0
        @inbounds for k in 1:n_th
            gk = thresh_gids[k]
            grp = groups[gk]
            pool_k = pools[grp.class_idx]
            q_next = _peek_group_threshold(pool_k, grp.group_local)
            rq = isfinite(q_next) ? max(0.0, q_next - Λ[gk]) : Inf
            if !isempty(pool_k.overflow_heaps)
                ag_ov, e_ov, α_ov = _peek_overflow_agent(pool_k, grp.group_local)
                if ag_ov != 0
                    acc_dose = (Λ_val !== nothing && Λ_exp !== nothing && Λ_val[gk] > 0.0) ?
                               _fs_safe_prod3_exp(α_ov, Λ_val[gk], 1.0, Λ_exp[gk]) :
                               _lr_safe_prod2(α_ov, Λ[gk])
                    rq_ov = max(0.0, e_ov - acc_dose)
                    if !isfinite(rq) || (α_ov > 0.0 && rq_ov < _lr_safe_prod2(α_ov, rq))
                        rq = rq_ov
                        ov_scale[gk] = α_ov
                        group_is_ov[gk] = true
                        any_ov_scale = true
                    end
                end
            end
            rem_Q[gk] = rq
            if rq == 0.0 && gh_tmp[gk] > 0.0
                return (t_cross = t, event_kind = :driven, g_star = gk, e_star = 0, g_star_is_ov = group_is_ov[gk],
                        chv_budget = chv_budget, chv_budget_seq = chv_budget_seq,
                        null_draw_seq = null_draw_seq)
            end
        end
    end
    ε_floor = pr_eff > 0.0 ? 0.0 : 1e-14

    chv_rhs! = _CHVRHS(
        t, t_limit, n_xc, thresh_gids, pr_eff, ε_floor, dxc_buf, gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u,
        driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
        cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
        inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp,
        any_ov_scale ? ov_scale : nothing
    )
    chv_stop = _CHVStop(t_limit - t, n_xc, thresh_gids, rem_Q)

    res_chv = _integrate_ode_step!(ws, chv_rhs!, y0, 0.0, chv_budget, inv_alg.ode_alg,
                                   inv_alg.abstol, inv_alg.reltol; stop_cond = chv_stop)
    y_end = res_chv.y
    t_end_cal = t + y_end[1]
    if res_chv.status === :failed
        _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u,
                              n_xc > 0 ? @view(y_end[2:(1 + n_xc)]) : xc, clamp(t_end_cal, t, t_limit),
                              driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                              cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                              inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp;
                              trial_stage = false)
        return (t_cross = clamp(t_end_cal, t, t_limit), event_kind = :failed, g_star = 0, e_star = 0, g_star_is_ov = false,
                chv_budget = chv_budget, chv_budget_seq = chv_budget_seq,
                null_draw_seq = null_draw_seq)
    end
    if n_xc > 0
        @inbounds for i in 1:n_xc
            xc[i] = y_end[1 + i]
        end
    end
    @inbounds for g in 1:nG
        yg = y_end[1 + n_xc + g]
        if yg > 0.0
            if group_is_ov[g]
                my, ey = frexp(yg); mα, eα = frexp(ov_scale[g])
                if Λ_val !== nothing && Λ_exp !== nothing
                    Λ_val[g], Λ_exp[g] = _lr_me_add(Λ_val[g], Λ_exp[g], my / mα, ey - eα)
                    Λ[g] = _lr_me_to_f64(Λ_val[g], Λ_exp[g])
                else
                    Λ[g] += ldexp(my / mα, ey - eα)
                end
            else
                Λ[g] += yg
                if Λ_val !== nothing && Λ_exp !== nothing
                    Λ_val[g], Λ_exp[g] = _lr_me_add(Λ_val[g], Λ_exp[g], yg, 0)
                end
            end
        end
        if !isfinite(Λ[g])
            if !isempty(pools)
                grp_ov = groups[g]
                _rebase_pool_group!(pools[grp_ov.class_idx], grp_ov.group_local, g, Λ, total_Λ, Λ_val, Λ_exp)
            else
                total_Λ !== nothing && (total_Λ[g] += Λ[g])
                Λ[g] = 0.0
                if Λ_val !== nothing && Λ_exp !== nothing
                    Λ_val[g] = 0.0
                    Λ_exp[g] = 0
                end
            end
            st_chv !== nothing && (st_chv.rebase_count += 1)
        end
    end
    if res_chv.status === :hit || t_end_cal > t_limit
        chv_budget_new = max(0.0, chv_budget - res_chv.t)
        if chv_budget_new == 0.0
            chv_budget_seq += 1
            chv_budget_new = draw_exp(noise, LANE_CHANNEL, 900_001, 0, chv_budget_seq)
        end
        # Check whether a generalized threshold group genuinely crossed on [t, t_limit].
        # Use strictly relative tolerance wrt `rq` when stopped at `t_limit` so tiny-pressure
        # calendar stops never falsely trigger small thresholds (e.g. rq = 1e-9 vs yg = 1e-20).
        hit_g = 0
        if n_th > 0
            span_seg = max(0.0, t_limit - t)
            tol_t = min(0.01 * span_seg, max(inv_alg.abstol, inv_alg.reltol * span_seg, 16.0 * eps(max(abs(t_limit), abs(t), 1.0))))
            stopped_before_limit = (t_end_cal < t_limit - tol_t)
            if stopped_before_limit || res_chv.status === :hit
                best_ratio = -Inf
                strict_hit_before = stopped_before_limit && res_chv.status === :hit
                @inbounds for k in 1:n_th
                    gk = thresh_gids[k]
                    rq = rem_Q[gk]
                    if isfinite(rq)
                        yg = y_end[1 + n_xc + gk]
                        yg > 0.0 || continue
                        ratio = rq == 0.0 ? Inf : (yg / rq - 1.0)
                        if strict_hit_before
                            if ratio > best_ratio
                                best_ratio = ratio
                                hit_g = gk
                            end
                        else
                            v = yg - rq
                            tol_g = if rq == 0.0
                                0.0
                            elseif stopped_before_limit
                                min(max(1e-6, inv_alg.reltol) * rq, max(1e-6 * rq, inv_alg.reltol * rq, 64.0 * eps(rq)))
                            else
                                min(max(inv_alg.reltol, 1e-9) * rq, max(inv_alg.reltol * rq, 64.0 * eps(rq)))
                            end
                            if v >= -tol_g && ratio > best_ratio
                                best_ratio = ratio
                                hit_g = gk
                            end
                        end
                    end
                end
            end
        end
        if hit_g > 0
            grp_h = groups[hit_g]
            if !group_is_ov[hit_g]
                q_h = _peek_group_threshold(pools[grp_h.class_idx], grp_h.group_local)
                if isfinite(q_h) && Λ[hit_g] < q_h
                    Λ[hit_g] = q_h
                    if Λ_val !== nothing && Λ_exp !== nothing
                        Λ_val[hit_g], Λ_exp[hit_g] = _lr_me_norm(q_h, 0)
                    end
                end
            end
            return (t_cross = clamp(t_end_cal, t, t_limit), event_kind = :driven, g_star = hit_g, e_star = 0,
                    g_star_is_ov = group_is_ov[hit_g],
                    chv_budget = chv_budget_new, chv_budget_seq = chv_budget_seq,
                    null_draw_seq = null_draw_seq)
        end
        return (t_cross = t_limit, event_kind = :limit, g_star = 0, e_star = 0, g_star_is_ov = false,
                chv_budget = chv_budget_new, chv_budget_seq = chv_budget_seq,
                null_draw_seq = null_draw_seq)
    else
        t_cross = min(t_end_cal, t_limit)
        chv_budget_seq += 1
        chv_budget_new = draw_exp(noise, LANE_CHANNEL, 900_001, 0, chv_budget_seq)

        _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t_cross,
                              driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                              cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                              inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp)
        λ_tot = _total_hybrid_rate(u, groups, gh_tmp, er_tmp, pr_eff)
        event_kind = :null
        g_star = 0
        e_star = 0
        if λ_tot > 0.0
            null_draw_seq += 1
            λ_sel = pr_eff > 0.0 ? λ_tot : max(λ_tot, 1e-14)
            u_pick = draw_uniform(noise, LANE_NULL, null_draw_seq, 0, 1) * λ_sel
            acc = 0.0
            picked = false
            @inbounds for g in 1:nG
                groups[g].threshold_dist === nothing || continue
                w = Float64(u[groups[g].src_sp]) * gh_tmp[g]
                acc += w
                if !picked && u_pick <= acc && w > 0.0
                    event_kind = :driven
                    g_star = g
                    picked = true
                end
            end
            @inbounds for e in 1:nE
                w = er_tmp[e]
                acc += w
                if !picked && u_pick <= acc && w > 0.0
                    event_kind = :entry
                    e_star = e
                    picked = true
                end
            end
        end
        return (t_cross = t_cross, event_kind = event_kind, g_star = g_star, e_star = e_star,
                g_star_is_ov = false,
                chv_budget = chv_budget_new, chv_budget_seq = chv_budget_seq,
                null_draw_seq = null_draw_seq)
    end
end

mutable struct _HybridLoopCounters
    t::Float64
    ev_seq::Int
    save_cursor::Int
    iv_cursor::Int
    n_events::Int
    n_null_jumps::Int
    null_draw_seq::Int
    entry_agent_seq::Int
    chv_budget::Float64
    chv_budget_seq::Int
    retcode::SciMLBase.ReturnCode.T
    cur_epoch::Int
    # Preserved ThinningInversion & CHVInversion state across output-only saveat checkpoints
    thin_active::Bool
    thin_win_end::Float64
    thin_t_cand::Float64
    thin_λ_bar::Float64
    thin_draw_seq::Int
    chv_pr_active::Bool
    chv_pr_eff::Float64
    rebase_count::Int
end

struct _QuadGroupIntegrand{FH, FB, CF, K, AM}
    g::Int
    driven_h_eval::_CompiledHazards{FH}
    driven_het_base_eval::_CompiledHazards{FB}
    het_rx_mode::Vector{Int}
    cflow::CF
    grp_rx_pos_g::Vector{Int}
    h_buf::Vector{Float64}
    h_alt_buf::Vector{Float64}
    u_counts::Vector{Float64}
    u_eff::Vector{Float64}
    u::Vector{Int}
    xc::Vector{Float64}
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}}
    has_het_inf::Bool
    kernel_vec::K
    active_inf_pool::AM
    u_eff_exp::Union{Nothing, Vector{Int}}
    scale_mult::Float64
end

@inline function (qi::_QuadGroupIntegrand{FH, FB, CF, K, AM})(s::Float64)::Float64 where {FH, FB, CF, K, AM}
    if K !== Nothing && qi.active_inf_pool !== nothing
        _update_kernel_u_eff!(qi.u_counts, qi.u_eff, qi.u, qi.inf_dists, qi.has_het_inf,
                              qi.kernel_vec, qi.active_inf_pool, s)
    end
    if !qi.has_het_inf && K === Nothing
        qi.driven_h_eval.eval!(qi.h_buf, qi.u_counts, s)
    else
        _eval_driven_hazards_het!(qi.h_buf, qi.h_alt_buf, qi.driven_h_eval,
                                  qi.driven_het_base_eval, qi.het_rx_mode,
                                  qi.u_counts, qi.u_eff, s, qi.u_eff_exp)
    end
    acc = 0.0
    @inbounds for p_idx in qi.grp_rx_pos_g
        hv = qi.h_buf[p_idx]
        if !isfinite(hv) || hv < -1e-12
            throw(DomainError(hv, "Invalid per-capita hazard $hv in QuadratureInversion at t=$s, u=$(qi.u)."))
        end
        if hv > 0.0
            acc += hv
        end
    end
    if CF !== Nothing && acc > 0.0
        hm = qi.cflow.hazard_multiplier
        if hm !== nothing
            mv = Float64(_eval_flow_hm_scaled(hm, qi.xc, qi.u_counts, qi.u_eff, qi.u, qi.u_eff_exp, qi.g, s, qi.has_het_inf, K !== Nothing))
            if !isfinite(mv) || mv < -1e-12
                throw(DomainError(mv, "ContinuousFlow hazard_multiplier returned invalid value $mv at t=$s for group $(qi.g)."))
            end
            acc = mv > 0.0 ? acc * mv : 0.0
        end
    end
    isfinite(acc) || throw(DomainError(acc, "Aggregate per-capita hazard overflowed Float64 in QuadratureInversion at t=$s for group $(qi.g)."))
    return qi.scale_mult == 1.0 ? acc : _lr_safe_prod2(acc, qi.scale_mult)
end

@inline function _accum_thinning_Λ!(
    Λ::Vector{Float64}, t_a::Float64, t_b::Float64, has_xc::Bool,
    gh_a::Vector{Float64}, gh_tmp::Vector{Float64}, er_tmp::Vector{Float64},
    h_buf::Vector{Float64}, h_alt_buf::Vector{Float64}, u_counts::Vector{Float64},
    u_eff::Vector{Float64}, u::Vector{Int}, xc::Vector{Float64},
    driven_h_eval::_CompiledHazards{FH}, driven_het_base_eval::_CompiledHazards{FB},
    het_rx_mode::Vector{Int}, entry_eval::_CompiledHazards{FE},
    cflow::CF, groups::Vector{_DrivenExitGroup}, grp_rx_pos::Vector{Vector{Int}},
    has_driven_rxs::Bool, has_entries::Bool,
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}}, has_het_inf::Bool,
    kernel_vec::K, active_inf_pool::AM,
    u_eff_exp::Union{Nothing, Vector{Int}} = nothing,
    Λ_val::Union{Nothing, Vector{Float64}} = nothing,
    Λ_exp::Union{Nothing, Vector{Int}} = nothing
) where {FH, FB, FE, CF, K, AM}
    dt_ab = t_b - t_a
    dt_ab > 0.0 || return nothing
    nG = length(groups)
    nG == 0 && return nothing
    if !has_xc
        # 2-point Gauss-Legendre on [t_a, t_b] (exact for degree <= 3)
        mid = 0.5 * (t_a + t_b)
        half = 0.5 * dt_ab
        off = half * 0.5773502691896257
        _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, mid - off,
                              driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                              cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                              inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp)
        @inbounds for g in 1:nG
            inc = half * gh_tmp[g]
            Λ[g] += inc
            if Λ_val !== nothing && Λ_exp !== nothing && inc > 0.0
                Λ_val[g], Λ_exp[g] = _lr_me_add(Λ_val[g], Λ_exp[g], inc, 0)
            end
        end
        _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, mid + off,
                              driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                              cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                              inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp)
        @inbounds for g in 1:nG
            inc = half * gh_tmp[g]
            Λ[g] += inc
            if Λ_val !== nothing && Λ_exp !== nothing && inc > 0.0
                Λ_val[g], Λ_exp[g] = _lr_me_add(Λ_val[g], Λ_exp[g], inc, 0)
            end
        end
    else
        # Trapezoidal rule using pre-step `gh_a` and post-step `gh_tmp` at `xc(t_b)`
        _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t_b,
                              driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                              cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                              inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp)
        half = 0.5 * dt_ab
        @inbounds for g in 1:nG
            inc = half * (gh_a[g] + gh_tmp[g])
            Λ[g] += inc
            if Λ_val !== nothing && Λ_exp !== nothing && inc > 0.0
                Λ_val[g], Λ_exp[g] = _lr_me_add(Λ_val[g], Λ_exp[g], inc, 0)
            end
        end
    end
    return nothing
end

function _step_thinning!(
    inv_alg::ThinningInversion{B, A},
    ws_xc::Union{Nothing, _DOPRI5Workspace},
    xc::Vector{Float64},
    Λ::Vector{Float64},
    t::Float64,
    t_limit::Float64,
    t_phys_limit::Float64,
    st::_HybridLoopCounters,
    noise::AbstractSellkeNoise,
    gh_tmp::Vector{Float64},
    er_tmp::Vector{Float64},
    h_buf::Vector{Float64},
    h_alt_buf::Vector{Float64},
    u_counts::Vector{Float64},
    u_eff::Vector{Float64},
    u::Vector{Int},
    driven_h_eval::_CompiledHazards{FH},
    driven_het_base_eval::_CompiledHazards{FB},
    het_rx_mode::Vector{Int},
    entry_eval::_CompiledHazards{FE},
    cflow::CF,
    groups::Vector{_DrivenExitGroup},
    grp_rx_pos::Vector{Vector{Int}},
    has_driven_rxs::Bool,
    has_entries::Bool,
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    kernel_vec::K,
    active_inf_pool::AM,
    u_eff_exp::Union{Nothing, Vector{Int}} = nothing,
    Λ_val::Union{Nothing, Vector{Float64}} = nothing,
    Λ_exp::Union{Nothing, Vector{Int}} = nothing
) where {B, A, FH, FB, FE, CF, K, AM}
    n_xc = length(xc)
    nG = length(groups)
    nE = length(er_tmp)
    has_xc = (CF !== Nothing && n_xc > 0)
    t_win_start = t
    xc_rhs! = has_xc ? _ThinningXCRHS(cflow, u) : nothing
    gh_start = has_xc ? Vector{Float64}(undef, nG) : Float64[]

    while t_win_start < t_limit
        # Either resume a proposal preserved across an output-only `saveat` checkpoint,
        # or start a new thinning window capped at `t_phys_limit` (never truncated by `saveat`!).
        t_win_end = 0.0
        λ_bar = 0.0
        t_cand = Inf
        cand_seq = 0
        if st.thin_active
            t_win_end = st.thin_win_end
            λ_bar = st.thin_λ_bar
            t_cand = st.thin_t_cand
            cand_seq = st.thin_draw_seq
            st.thin_active = false
        else
            t_win_end = min(t_phys_limit, t_win_start + inv_alg.window)
            if !(t_win_end > t_win_start)
                throw(ArgumentError("ThinningInversion window step underflowed at t=$t_win_start (window=$(inv_alg.window), t_phys_limit=$t_phys_limit)."))
            end
            λ_bar = Float64(inv_alg.upper_bound(xc, u, t_win_start, t_win_end))
            (isfinite(λ_bar) && λ_bar >= 0.0) ||
                throw(DomainError(λ_bar, "ThinningInversion upper_bound must be finite and >= 0."))
            if λ_bar == 0.0
                _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t_win_start,
                                      driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                                      cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                                      inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp)
                λ_chk0 = _total_hybrid_rate(u, groups, gh_tmp, er_tmp, 0.0)
                if λ_chk0 > 0.0
                    throw(DomainError(λ_chk0, "ThinningInversion bound violation at window start t=$t_win_start: true hazard λ=$λ_chk0 > upper bound λ_bar=0.0."))
                end
                t_cand = Inf
                cand_seq = st.null_draw_seq
            else
                st.null_draw_seq += 1
                cand_seq = st.null_draw_seq
                dt_cand = draw_exp(noise, LANE_NULL, cand_seq, 0, 1) / λ_bar
                t_cand = t_win_start + dt_cand
            end
        end

        # Determine target stop inside [t_win_start, min(t_limit, t_win_end)]
        t_seg_cap = min(t_limit, t_win_end)
        if t_cand > t_seg_cap
            # No proposal fires before `t_seg_cap`; advance xc & diagnostic Λ to `t_seg_cap`.
            if has_xc
                _eval_hybrid_hazards!(gh_start, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t_win_start,
                                      driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                                      cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                                      inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp)
                res_xc = _integrate_ode_step!(ws_xc::_DOPRI5Workspace, xc_rhs!, xc, t_win_start, t_seg_cap,
                                              inv_alg.ode_alg, inv_alg.abstol, inv_alg.reltol)
                res_xc.status === :failed && return (t_cross = res_xc.t, event_kind = :failed, g_star = 0, e_star = 0)
                copyto!(xc, res_xc.y)
            end
            _accum_thinning_Λ!(Λ, t_win_start, t_seg_cap, has_xc, gh_start, gh_tmp, er_tmp,
                               h_buf, h_alt_buf, u_counts, u_eff, u, xc,
                               driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                               cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                               inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp, Λ_val, Λ_exp)
            if λ_bar == 0.0
                if !has_xc
                    t_mid = 0.5 * (t_win_start + t_seg_cap)
                    _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t_mid,
                                          driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                                          cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                                          inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp)
                    λ_chkm = _total_hybrid_rate(u, groups, gh_tmp, er_tmp, 0.0)
                    if λ_chkm > 0.0
                        throw(DomainError(λ_chkm, "ThinningInversion bound violation at window midpoint t=$t_mid: true hazard λ=$λ_chkm > upper bound λ_bar=0.0."))
                    end
                end
                _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t_seg_cap,
                                      driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                                      cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                                      inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp)
                λ_chk1 = _total_hybrid_rate(u, groups, gh_tmp, er_tmp, 0.0)
                if λ_chk1 > 0.0
                    throw(DomainError(λ_chk1, "ThinningInversion bound violation at window end t=$t_seg_cap: true hazard λ=$λ_chk1 > upper bound λ_bar=0.0."))
                end
            end
            if t_seg_cap < t_win_end
                # Stopped early solely for an output-only `saveat` checkpoint: preserve proposal!
                st.thin_active = true
                st.thin_win_end = t_win_end
                st.thin_t_cand = t_cand
                st.thin_λ_bar = λ_bar
                st.thin_draw_seq = cand_seq
                return (t_cross = t_seg_cap, event_kind = :limit, g_star = 0, e_star = 0)
            end
            t_win_start = t_win_end
            continue
        end

        # Proposal t_cand <= t_seg_cap: integrate xc and diagnostic Λ to t_cand
        if has_xc
            _eval_hybrid_hazards!(gh_start, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t_win_start,
                                  driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                                  cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                                  inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp)
            res_xc = _integrate_ode_step!(ws_xc::_DOPRI5Workspace, xc_rhs!, xc, t_win_start, t_cand,
                                          inv_alg.ode_alg, inv_alg.abstol, inv_alg.reltol)
            res_xc.status === :failed && return (t_cross = res_xc.t, event_kind = :failed, g_star = 0, e_star = 0)
            copyto!(xc, res_xc.y)
        end
        _accum_thinning_Λ!(Λ, t_win_start, t_cand, has_xc, gh_start, gh_tmp, er_tmp,
                           h_buf, h_alt_buf, u_counts, u_eff, u, xc,
                           driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                           cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                           inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp, Λ_val, Λ_exp)
        _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t_cand,
                              driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                              cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                              inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp)
        λ_true = _total_hybrid_rate(u, groups, gh_tmp, er_tmp, 0.0)
        if λ_true > λ_bar * (1.0 + 1e-12)
            throw(DomainError(λ_true, "ThinningInversion bound violation detected at candidate t=$t_cand: true hazard λ=$λ_true > upper bound λ_bar=$λ_bar (ADR-007)."))
        end
        u_acc = draw_uniform(noise, LANE_NULL, cand_seq, 1, 1) * λ_bar
        if u_acc <= λ_true
            acc = 0.0
            event_kind = :limit
            g_star = 0
            e_star = 0
            last_kind = :limit
            last_g = 0
            last_e = 0
            picked = false
            @inbounds for g in 1:nG
                w = Float64(u[groups[g].src_sp]) * gh_tmp[g]
                if w > 0.0
                    last_kind = :driven
                    last_g = g
                    acc += w
                    if !picked && u_acc <= acc
                        event_kind = :driven
                        g_star = g
                        picked = true
                    end
                end
            end
            @inbounds for e in 1:nE
                w = er_tmp[e]
                if w > 0.0
                    last_kind = :entry
                    last_e = e
                    acc += w
                    if !picked && u_acc <= acc
                        event_kind = :entry
                        e_star = e
                        picked = true
                    end
                end
            end
            if !picked && last_kind !== :limit
                event_kind = last_kind
                g_star = last_g
                e_star = last_e
            end
            return (t_cross = t_cand, event_kind = event_kind, g_star = g_star, e_star = e_star)
        else
            st.n_null_jumps += 1
            t_win_start = t_cand
        end
    end
    return (t_cross = t_limit, event_kind = :limit, g_star = 0, e_star = 0)
end

function _collect_ifelse_time_stops!(stops::Vector{Float64}, ex, iv_sym, pdict::Dict{Any, Float64})
    ex_u = Symbolics.unwrap(ex)
    Symbolics.iscall(ex_u) || return nothing
    op = Symbolics.operation(ex_u)
    args = Symbolics.arguments(ex_u)
    if op === ifelse && length(args) == 3
        _collect_cond_time_stops!(stops, args[1], iv_sym, pdict)
    end
    for a in args
        _collect_ifelse_time_stops!(stops, a, iv_sym, pdict)
    end
    return nothing
end

function _collect_cond_time_stops!(stops::Vector{Float64}, cond, iv_sym, pdict::Dict{Any, Float64})
    c_u = Symbolics.unwrap(cond)
    Symbolics.iscall(c_u) || return nothing
    op = Symbolics.operation(c_u)
    args = Symbolics.arguments(c_u)
    if (op === (&) || op === (|) || op === (!))
        for a in args
            _collect_cond_time_stops!(stops, a, iv_sym, pdict)
        end
    elseif length(args) == 2 && (op === (>=) || op === (>) || op === (<=) || op === (<) || op === (==))
        if isequal(args[1], iv_sym)
            v = _extract_const_float(Symbolics.substitute(args[2], pdict))
            v !== nothing && isfinite(v) && push!(stops, v)
        elseif isequal(args[2], iv_sym)
            v = _extract_const_float(Symbolics.substitute(args[1], pdict))
            v !== nothing && isfinite(v) && push!(stops, v)
        end
    end
    return nothing
end

function _extract_time_breakpoints(adapted::AdaptedSystem, param_values::Dict{Any, Float64},
                                   t0::Float64, t_end::Float64)::Vector{Float64}
    stops = Float64[]
    iv_sym = Symbolics.unwrap(adapted.iv)
    Base.@lock _SYMBOLICS_LOCK begin
        for rx in adapted.reactions
            rx.time_dependent || continue
            _collect_ifelse_time_stops!(stops, rx.propensity_expr, iv_sym, param_values)
        end
    end
    isempty(stops) && return stops
    filter!(s -> t0 < s < t_end, stops)
    sort!(stops)
    unique!(stops)
    return stops
end

function _hybrid_inner_loop!(
    inv_alg::IA,
    cflow::CF,
    driven_h_eval::_CompiledHazards{FH},
    driven_het_base_eval::_CompiledHazards{FB},
    entry_eval::_CompiledHazards{FE},
    kernel_vec::K,
    active_inf_pool::AM,
    adapted::AdaptedSystem,
    sc::StructuralClassification,
    plan::_DrivenPlan,
    auto_exits_vec::Vector{Union{Nothing, CompiledAutonomousExit}},
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    has_time_dep::Bool,
    pools::Vector{_DrivenClassPool},
    event_heap::BinaryMinHeap{_AutoEvent},
    absorbing_occ::Vector{Vector{Tuple{UInt64, Float64, Float64, Float64, Int, Int}}},
    track_absorbing::BitVector,
    noise::AbstractSellkeNoise,
    u::Vector{Int},
    u_counts::Vector{Float64},
    u_eff::Vector{Float64},
    raw_sev::Vector{Float64},
    xc::Vector{Float64},
    xc_ts::Vector{Float64},
    xc_vals::Vector{Vector{Float64}},
    Λ::Vector{Float64},
    entry_residuals::Vector{Float64},
    entry_fire_idx::Vector{Int},
    agg_rank::Vector{Int},
    gh_tmp::Vector{Float64},
    er_tmp::Vector{Float64},
    h_buf::Vector{Float64},
    h_alt_buf::Vector{Float64},
    outcome_w::Vector{Float64},
    ws_ode::Union{Nothing, _DOPRI5Workspace},
    y0_buf::Vector{Float64},
    rem_Q::Vector{Float64},
    rem_E::Vector{Float64},
    thresh_gids::Vector{Int},
    dxc_buf::Vector{Float64},
    ts::Vector{Float64},
    us::Vector{Vector{Int}},
    save_grid::Union{Nothing, Vector{Float64}},
    save_events::Bool,
    ev_times::Union{Nothing, Vector{Float64}},
    ev_rxs::Union{Nothing, Vector{Int}},
    ev_eids::Union{Nothing, Vector{UInt64}},
    ev_enters::Union{Nothing, Vector{Float64}},
    ev_init_ages::Union{Nothing, Vector{Float64}},
    ivs::Vector{ScheduledIntervention},
    t_end::Float64,
    maxevents::Int,
    st::_HybridLoopCounters,
    het_rx_mode::Vector{Int},
    driven_inf_weights::Vector{Dict{UInt64, Float64}},
    time_bps::Vector{Float64} = Float64[],
    u_eff_exp::Union{Nothing, Vector{Int}} = nothing,
    Λ_val::Union{Nothing, Vector{Float64}} = nothing,
    Λ_exp::Union{Nothing, Vector{Int}} = nothing,
    total_Λ::Union{Nothing, Vector{Float64}} = nothing
)::Bool where {IA <: AbstractHazardInversion, CF, FH, FB, FE, K, AM}
    groups = plan.groups
    groups_by_class = plan.groups_by_class
    driven_to_class_vec = plan.driven_to_class_vec
    grp_rx_pos = plan.grp_rx_pos
    entry_rxs = plan.entry_rxs
    is_auto = plan.is_auto
    auto_list = plan.active_auto
    reactions = adapted.reactions
    n_sp = length(u)
    n_xc = length(xc)
    nG = length(groups)
    has_driven_rxs = !isempty(plan.driven_rx_list)
    has_entries = !isempty(entry_rxs)
    has_kernels = (K !== Nothing)
    has_thresh = !isempty(thresh_gids)
    is_aggregate_inverter = (IA <: CHVInversion) || (IA <: ThinningInversion)
    use_pools = !isempty(pools)
    quad_pts = Float64[]
    h_exp_buf = zeros(Int, length(h_buf))
    gh_exp_buf = zeros(Int, nG)
    t_start_loop = isempty(ts) ? st.t : ts[1]

    while st.t <= t_end
        t = st.t
        t_auto = isempty(event_heap) ? Inf : first(event_heap).time
        t_iv = st.iv_cursor <= length(ivs) ? ivs[st.iv_cursor].time : Inf
        t_save = Inf
        if n_xc > 0 && save_grid !== nothing
            k_sv = st.save_cursor
            while k_sv <= length(save_grid) && save_grid[k_sv] <= t
                k_sv += 1
            end
            if k_sv <= length(save_grid)
                t_save = save_grid[k_sv]
            end
        end
        t_bp = Inf
        if !isempty(time_bps)
            for bp in time_bps
                if bp > t
                    t_bp = bp
                    break
                end
            end
        end
        t_phys_limit = min(t_end, t_auto, t_iv, t_bp)
        t_limit = min(t_phys_limit, t_save)

        t_cross = t_limit
        event_kind = :limit
        g_star = 0
        e_star = 0
        g_star_is_ov = false

        if t_limit > t
            if IA <: CalendarTimeInversion
                step_r = _step_calendar_time!(
                    inv_alg, ws_ode::_DOPRI5Workspace, y0_buf, rem_Q, rem_E, dxc_buf,
                    xc, Λ, entry_residuals, pools, t, t_limit,
                    gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u,
                    driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                    cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                    inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp,
                    Λ_val, Λ_exp, has_time_dep, h_exp_buf, gh_exp_buf, total_Λ, st
                )
                t_cross = step_r.t_cross
                event_kind = step_r.event_kind
                g_star = step_r.g_star
                e_star = step_r.e_star
                g_star_is_ov = step_r.g_star_is_ov

            elseif IA <: AnalyticInversion
                best_t = t_limit
                for g in 1:nG
                    u[groups[g].src_sp] > 0 || continue
                    pool_g = pools[groups[g].class_idx]
                    q_next = _peek_group_threshold(pool_g, groups[g].group_local)
                    rq = isfinite(q_next) ? max(0.0, q_next - Λ[g]) : Inf
                    is_ov_g = false
                    scale_g = 1.0
                    if !isempty(pool_g.overflow_heaps)
                        ag_ov, e_ov, α_ov = _peek_overflow_agent(pool_g, groups[g].group_local)
                        if ag_ov != 0
                            acc_dose = (Λ_val !== nothing && Λ_exp !== nothing && Λ_val[g] > 0.0) ?
                                       _fs_safe_prod3_exp(α_ov, Λ_val[g], 1.0, Λ_exp[g]) :
                                       _lr_safe_prod2(α_ov, Λ[g])
                            e_rem = max(0.0, e_ov - acc_dose)
                            if !isfinite(rq) || e_rem == 0.0 || (rq > 0.0 && (log(e_rem) - log(α_ov)) < log(rq))
                                rq = e_rem
                                scale_g = α_ov
                                is_ov_g = true
                            end
                        end
                    end
                    isfinite(rq) || continue
                    Δ = rq
                    raw_inc = Float64(inv_alg.cum_hazard_fn(u, g, t, best_t))
                    tot_inc = is_ov_g ? _lr_safe_prod2(scale_g, raw_inc) : raw_inc
                    if (Δ > 0.0 && tot_inc >= Δ) || (Δ == 0.0 && tot_inc > 0.0)
                        tg = if !is_ov_g && inv_alg.inv_cum_hazard_fn !== nothing
                            Float64(inv_alg.inv_cum_hazard_fn(u, g, t, Δ))
                        elseif Δ == 0.0
                            lo_a, hi_a = t, best_t
                            for _ in 1:80
                                ulp_a = max(16.0 * eps(max(abs(lo_a), abs(hi_a))), floatmin(Float64))
                                (hi_a - lo_a <= max(ulp_a, inv_alg.abstol, inv_alg.reltol * max(abs(lo_a), abs(hi_a)))) && break
                                mid_a = lo_a + 0.5 * (hi_a - lo_a)
                                if Float64(inv_alg.cum_hazard_fn(u, g, t, mid_a)) > 0.0
                                    hi_a = mid_a
                                else
                                    lo_a = mid_a
                                end
                            end
                            lo_a == t ? t : (lo_a + 0.5 * (hi_a - lo_a))
                        else
                            let cum_fn = inv_alg.cum_hazard_fn, u_c = u, g_c = g, t_c = t, Δ_c = Δ, sc_c = scale_g, ov_c = is_ov_g
                                Roots.find_zero(s -> (ov_c ? _lr_safe_prod2(sc_c, Float64(cum_fn(u_c, g_c, t_c, s))) : Float64(cum_fn(u_c, g_c, t_c, s))) - Δ_c,
                                                (t_c, best_t), Roots.AlefeldPotraShi();
                                                xatol = inv_alg.abstol, xrtol = inv_alg.reltol)
                            end
                        end
                        if tg <= best_t
                            best_t = tg
                            event_kind = :driven
                            g_star = g
                            g_star_is_ov = is_ov_g
                        end
                    end
                end
                t_cross = best_t
                for g in 1:nG
                    if u[groups[g].src_sp] > 0
                        inc_g = Float64(inv_alg.cum_hazard_fn(u, g, t, t_cross))
                        Λ[g] += inc_g
                        if Λ_val !== nothing && Λ_exp !== nothing && inc_g > 0.0 && isfinite(inc_g)
                            Λ_val[g], Λ_exp[g] = _lr_me_add(Λ_val[g], Λ_exp[g], inc_g, 0)
                        end
                        if !isfinite(Λ[g])
                            _rebase_pool_group!(pools[groups[g].class_idx], groups[g].group_local, g, Λ, total_Λ, Λ_val, Λ_exp)
                            st.rebase_count += 1
                        end
                    end
                end

            elseif IA <: QuadratureInversion
                bps = isempty(inv_alg.breakpoints) ? Float64[] : Float64[bp for bp in inv_alg.breakpoints if t < bp < t_limit]
                best_t = t_limit
                if !has_het_inf && !has_kernels
                    @inbounds for i in 1:n_sp
                        fv = Float64(u[i])
                        u_counts[i] = fv
                        u_eff[i] = fv
                    end
                else
                    @inbounds for i in 1:n_sp
                        fv = Float64(u[i])
                        u_counts[i] = fv
                        if u[i] == 0
                            u_eff[i] = 0.0
                        elseif inf_dists[i] === nothing && !_has_kernel(kernel_vec, i)
                            u_eff[i] = fv
                        end
                    end
                end
                quad_seg_me = (g::Int, a::Float64, b::Float64, sc_m::Float64) -> begin
                    b <= a && return (0.0, 0)
                    empty!(quad_pts)
                    push!(quad_pts, a)
                    for bp in bps
                        if a < bp < b
                            push!(quad_pts, bp)
                        end
                    end
                    push!(quad_pts, b)
                    # Probe midpoint to choose a power-of-2 downscale shift so QuadGK never overflows Ik - Ig = Inf - Inf
                    probe_ig = _QuadGroupIntegrand(
                        g, driven_h_eval, driven_het_base_eval, het_rx_mode,
                        cflow, grp_rx_pos[g], h_buf, h_alt_buf, u_counts, u_eff, u, xc,
                        inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp, sc_m
                    )
                    h_probe = max(probe_ig(0.5 * (a + b)), probe_ig(a), probe_ig(b))
                    sh = 0
                    if h_probe > 0.0
                        _, eh = frexp(h_probe)
                        _, ew = frexp(b - a)
                        if eh + ew > 800
                            sh = eh + ew - 100
                        end
                    end
                    integrand_g = sh == 0 ? probe_ig : _QuadGroupIntegrand(
                        g, driven_h_eval, driven_het_base_eval, het_rx_mode,
                        cflow, grp_rx_pos[g], h_buf, h_alt_buf, u_counts, u_eff, u, xc,
                        inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp, ldexp(sc_m, -sh)
                    )
                    acc = 0.0
                    for pi in 1:(length(quad_pts) - 1)
                        acc += _sellke_quadrature(integrand_g, quad_pts[pi], quad_pts[pi + 1];
                                                 abstol = sh == 0 ? inv_alg.abstol : 0.0, reltol = inv_alg.reltol)
                    end
                    return _lr_me_norm(acc, sh)
                end
                best_inc_v = 0.0
                best_inc_e = 0
                best_scale = 1.0
                for g in 1:nG
                    u[groups[g].src_sp] > 0 || continue
                    pool_g = pools[groups[g].class_idx]
                    q_next = _peek_group_threshold(pool_g, groups[g].group_local)
                    rq = isfinite(q_next) ? max(0.0, q_next - Λ[g]) : Inf
                    is_ov_g = false
                    scale_g = 1.0
                    if !isempty(pool_g.overflow_heaps)
                        ag_ov, e_ov, α_ov = _peek_overflow_agent(pool_g, groups[g].group_local)
                        if ag_ov != 0
                            acc_dose = (Λ_val !== nothing && Λ_exp !== nothing && Λ_val[g] > 0.0) ?
                                       _fs_safe_prod3_exp(α_ov, Λ_val[g], 1.0, Λ_exp[g]) :
                                       _lr_safe_prod2(α_ov, Λ[g])
                            e_rem = max(0.0, e_ov - acc_dose)
                            if !isfinite(rq) || e_rem == 0.0 || (rq > 0.0 && (log(e_rem) - log(α_ov)) < log(rq))
                                rq = e_rem
                                scale_g = α_ov
                                is_ov_g = true
                            end
                        end
                    end
                    isfinite(rq) || continue
                    Δ = rq
                    Δ_v, Δ_e = _lr_me_norm(Δ, 0)
                    tot_v, tot_e = quad_seg_me(g, t, best_t, scale_g)
                    reached = Δ > 0.0 ? _lr_me_ge_f64(tot_v, tot_e, Δ) : (tot_v > 0.0)
                    if reached
                        lo, hi = t, best_t
                        acc_lo_v, acc_lo_e = 0.0, 0
                        acc_hi_v, acc_hi_e = tot_v, tot_e
                        atol_t = inv_alg.abstol
                        rtol_t = inv_alg.reltol
                        tol_h = max(atol_t, rtol_t * max(Δ, 0.0))
                        for _ in 1:80
                            ulp_t = max(16.0 * eps(max(abs(lo), abs(hi))), floatmin(Float64))
                            diff_v, diff_e = _lr_me_sub_nonneg(acc_hi_v, acc_hi_e, acc_lo_v, acc_lo_e)
                            if hi - lo <= ulp_t ||
                               (hi - lo <= max(atol_t, rtol_t * max(abs(lo), abs(hi), hi - t)) &&
                                _lr_me_to_f64(diff_v, diff_e) <= tol_h)
                                break
                            end
                            mid = lo + 0.5 * (hi - lo)
                            inc_lv, inc_le = quad_seg_me(g, lo, mid, scale_g)
                            val_mv, val_me = _lr_me_add(acc_lo_v, acc_lo_e, inc_lv, inc_le)
                            if (Δ > 0.0 ? _lr_me_ge_f64(val_mv, val_me, Δ) : (val_mv > 0.0))
                                hi = mid
                                acc_hi_v, acc_hi_e = val_mv, val_me
                            else
                                lo = mid
                                acc_lo_v, acc_lo_e = val_mv, val_me
                            end
                        end
                        tg = (Δ == 0.0 && lo == t) ? t : (lo + 0.5 * (hi - lo))
                        if tg <= best_t
                            best_t = tg
                            sv, se = _lr_me_add(acc_lo_v, acc_lo_e, acc_hi_v, acc_hi_e)
                            best_inc_v, best_inc_e = _lr_me_norm(sv, se - 1)
                            best_scale = scale_g
                            event_kind = :driven
                            g_star = g
                            g_star_is_ov = is_ov_g
                        end
                    end
                end
                t_cross = best_t
                for g in 1:nG
                    if u[groups[g].src_sp] > 0
                        if g == g_star && event_kind === :driven && g_star_is_ov
                            if best_inc_v > 0.0
                                mα, eα = frexp(best_scale)
                                dv, de = _lr_me_norm(best_inc_v / mα, best_inc_e - eα)
                                if Λ_val !== nothing && Λ_exp !== nothing
                                    Λ_val[g], Λ_exp[g] = _lr_me_add(Λ_val[g], Λ_exp[g], dv, de)
                                    Λ[g] = _lr_me_to_f64(Λ_val[g], Λ_exp[g])
                                else
                                    Λ[g] += _lr_me_to_f64(dv, de)
                                end
                            end
                        else
                            inc_v, inc_e = (g == g_star && event_kind === :driven) ? (best_inc_v, best_inc_e) : quad_seg_me(g, t, t_cross, 1.0)
                            if Λ_val !== nothing && Λ_exp !== nothing && inc_v > 0.0
                                Λ_val[g], Λ_exp[g] = _lr_me_add(Λ_val[g], Λ_exp[g], inc_v, inc_e)
                                Λ[g] = _lr_me_to_f64(Λ_val[g], Λ_exp[g])
                            else
                                Λ[g] += _lr_me_to_f64(inc_v, inc_e)
                            end
                        end
                        if !isfinite(Λ[g])
                            _rebase_pool_group!(pools[groups[g].class_idx], groups[g].group_local, g, Λ, total_Λ, Λ_val, Λ_exp)
                            st.rebase_count += 1
                        end
                    end
                end

            elseif IA <: CHVInversion
                step_r = _step_chv!(
                    inv_alg, ws_ode::_DOPRI5Workspace, y0_buf, rem_Q, thresh_gids, dxc_buf,
                    xc, Λ, pools, t, t_limit, st.chv_budget, st.chv_budget_seq, st.null_draw_seq, noise,
                    gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u,
                    driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                    cflow, groups, grp_rx_pos, has_driven_rxs, has_entries, has_time_dep,
                    inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp, Λ_val, Λ_exp,
                    t_phys_limit, st, total_Λ, h_exp_buf, gh_exp_buf
                )
                t_cross = step_r.t_cross
                event_kind = step_r.event_kind
                g_star = step_r.g_star
                e_star = step_r.e_star
                g_star_is_ov = step_r.g_star_is_ov
                st.chv_budget = step_r.chv_budget
                st.chv_budget_seq = step_r.chv_budget_seq
                st.null_draw_seq = step_r.null_draw_seq

            elseif IA <: ThinningInversion
                step_r = _step_thinning!(
                    inv_alg, ws_ode, xc, Λ, t, t_limit, t_phys_limit,
                    st, noise,
                    gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u,
                    driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                    cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                    inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp, Λ_val, Λ_exp
                )
                t_cross = step_r.t_cross
                event_kind = step_r.event_kind
                g_star = step_r.g_star
                e_star = step_r.e_star
                g_star_is_ov = false
            else
                error("Unsupported hazard inversion backend `$(typeof(inv_alg))`.")
            end
        elseif use_pools
            # Drain simultaneous already-reached thresholds at `t == t_limit` (including exact terminal
            # horizon `t == t_end`) while preserving zero-hazard guards, simultaneous intervention/zero-dwell
            # priority, and `maxevents`.
            cand_gids = is_aggregate_inverter ? thresh_gids : (1:nG)
            has_zero_dwell_auto = !isempty(event_heap) && t_auto <= t && first(event_heap).time <= first(event_heap).enter_time
            allow_boundary_tie = (t_iv > t) && !has_zero_dwell_auto
            need_h_eval = false
            for g in cand_gids
                u[groups[g].src_sp] > 0 || continue
                pool_g = pools[groups[g].class_idx]
                q_next = _peek_group_threshold(pool_g, groups[g].group_local)
                if isfinite(q_next) && q_next <= Λ[g]
                    if q_next < Λ[g]
                        t_cross = t
                        event_kind = :driven
                        g_star = g
                        g_star_is_ov = false
                        break
                    elseif allow_boundary_tie
                        need_h_eval = true
                    end
                end
                if !isempty(pool_g.overflow_heaps)
                    ag_ov, e_ov, α_ov = _peek_overflow_agent(pool_g, groups[g].group_local)
                    if ag_ov != 0
                        acc_dose = (Λ_val !== nothing && Λ_exp !== nothing && Λ_val[g] > 0.0) ?
                                   _fs_safe_prod3_exp(α_ov, Λ_val[g], 1.0, Λ_exp[g]) :
                                   _lr_safe_prod2(α_ov, Λ[g])
                        if e_ov <= acc_dose
                            if e_ov < acc_dose
                                t_cross = t
                                event_kind = :driven
                                g_star = g
                                g_star_is_ov = true
                                break
                            elseif allow_boundary_tie
                                need_h_eval = true
                            end
                        end
                    end
                end
            end
            if event_kind === :limit && need_h_eval
                if !(IA <: AnalyticInversion)
                    _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t,
                                          driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                                          cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                                          inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp;
                                          h_exp = h_exp_buf, gh_exp = gh_exp_buf)
                    for g in cand_gids
                        u[groups[g].src_sp] > 0 || continue
                        gh_tmp[g] > 0.0 || continue
                        pool_g = pools[groups[g].class_idx]
                        q_next = _peek_group_threshold(pool_g, groups[g].group_local)
                        if isfinite(q_next) && q_next <= Λ[g]
                            t_cross = t
                            event_kind = :driven
                            g_star = g
                            g_star_is_ov = false
                            break
                        end
                        if !isempty(pool_g.overflow_heaps)
                            ag_ov, e_ov, α_ov = _peek_overflow_agent(pool_g, groups[g].group_local)
                            if ag_ov != 0
                                acc_dose = (Λ_val !== nothing && Λ_exp !== nothing && Λ_val[g] > 0.0) ?
                                           _fs_safe_prod3_exp(α_ov, Λ_val[g], 1.0, Λ_exp[g]) :
                                           _lr_safe_prod2(α_ov, Λ[g])
                                if e_ov <= acc_dose
                                    t_cross = t
                                    event_kind = :driven
                                    g_star = g
                                    g_star_is_ov = true
                                    break
                                end
                            end
                        end
                    end
                else
                    δ_probe = max(1e-12 * max(abs(t), 1.0), 16.0 * eps(max(abs(t), 1.0)))
                    for g in cand_gids
                        u[groups[g].src_sp] > 0 || continue
                        h_pos = if t < t_end
                            t_probe = min(t_end, max(nextfloat(t), t + δ_probe))
                            try Float64(inv_alg.cum_hazard_fn(u, g, t, t_probe)) > 0.0 catch; false end
                        elseif t > t_start_loop
                            t_probe_lo = max(t_start_loop, min(prevfloat(t), t - δ_probe))
                            try Float64(inv_alg.cum_hazard_fn(u, g, t_probe_lo, t)) > 0.0 catch; false end
                        else
                            false
                        end
                        h_pos || continue
                        pool_g = pools[groups[g].class_idx]
                        q_next = _peek_group_threshold(pool_g, groups[g].group_local)
                        if isfinite(q_next) && q_next <= Λ[g]
                            t_cross = t
                            event_kind = :driven
                            g_star = g
                            g_star_is_ov = false
                            break
                        end
                        if !isempty(pool_g.overflow_heaps)
                            ag_ov, e_ov, α_ov = _peek_overflow_agent(pool_g, groups[g].group_local)
                            if ag_ov != 0
                                acc_dose = (Λ_val !== nothing && Λ_exp !== nothing && Λ_val[g] > 0.0) ?
                                           _fs_safe_prod3_exp(α_ov, Λ_val[g], 1.0, Λ_exp[g]) :
                                           _lr_safe_prod2(α_ov, Λ[g])
                                if e_ov <= acc_dose
                                    t_cross = t
                                    event_kind = :driven
                                    g_star = g
                                    g_star_is_ov = true
                                    break
                                end
                            end
                        end
                    end
                end
            end
        end

        if event_kind === :failed
            if save_grid !== nothing
                while st.save_cursor <= length(save_grid) && save_grid[st.save_cursor] <= t_cross
                    push!(ts, save_grid[st.save_cursor])
                    push!(us, copy(u))
                    st.save_cursor += 1
                end
                if isempty(ts) || ts[end] < t_cross
                    push!(ts, t_cross)
                    push!(us, copy(u))
                end
            end
            st.t = t_cross
            st.retcode = SciMLBase.ReturnCode.Failure
            return false
        end

        # Accumulate exact autonomous severity over constant-u interval [t, t_cross]
        dt_span = t_cross - t
        if dt_span > 0.0
            @inbounds for u_idx in auto_list
                if u[u_idx] > 0
                    raw_sev[u_idx] += Float64(u[u_idx]) * dt_span
                end
            end
        end

        # Flush saveat strictly before t_cross
        if save_grid !== nothing
            while st.save_cursor <= length(save_grid) && save_grid[st.save_cursor] < t_cross
                push!(ts, save_grid[st.save_cursor])
                push!(us, copy(u))
                st.save_cursor += 1
            end
        end

        st.t = t_cross
        t = t_cross

        if event_kind === :null
            st.n_null_jumps += 1
            st.chv_pr_active = false
            continue
        end

        if st.n_events >= maxevents && (event_kind === :driven || event_kind === :entry || event_kind === :auto)
            if save_grid !== nothing
                while st.save_cursor <= length(save_grid) && save_grid[st.save_cursor] <= t
                    push!(ts, save_grid[st.save_cursor])
                    push!(us, copy(u))
                    st.save_cursor += 1
                end
                if isempty(ts) || ts[end] < t
                    push!(ts, t)
                    push!(us, copy(u))
                end
            end
            st.retcode = SciMLBase.ReturnCode.MaxIters
            return false
        end

        fired_rx = 0
        fired_eid = UInt64(0)
        fired_enter = NaN
        fired_init_age = 0.0
        state_changed = false

        if event_kind === :driven
            grp = groups[g_star]
            eid = if is_aggregate_inverter
                if !isempty(pools)
                    pool_c = pools[grp.class_idx]
                    if has_thresh && grp.threshold_dist !== nothing
                        if g_star_is_ov
                            _pop_overflow_individual!(pool_c, grp.group_local)
                        else
                            _, e_pop = _pop_group_individual!(pool_c, grp.group_local, noise)
                            e_pop
                        end
                    elseif pool_c.track_active_list
                        _pop_random_active!(pool_c, noise, st.n_events + 1, 2)
                    else
                        rk = agg_rank[g_star]
                        agg_rank[g_star] += 1
                        pack_entity_id(length(sc.driven) + g_star, rk)
                    end
                else
                    rk = agg_rank[g_star]
                    agg_rank[g_star] += 1
                    pack_entity_id(length(sc.driven) + g_star, rk)
                end
            else
                if g_star_is_ov
                    _pop_overflow_individual!(pools[grp.class_idx], grp.group_local)
                else
                    _, e_pop = _pop_group_individual!(pools[grp.class_idx], grp.group_local, noise)
                    e_pop
                end
            end
            fired_eid = eid

            n_out = length(grp.outcome_nets)
            out_idx = 1
            h_eval_done = false
            if n_out > 1
                _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t,
                                      driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                                      cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                                      inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp;
                                      h_exp = h_exp_buf, gh_exp = gh_exp_buf)
                h_eval_done = true
                rpos = grp_rx_pos[g_star]
                max_he = typemin(Int)
                for oi in 1:n_out
                    for local_ri in grp.outcome_rx_groups[oi]
                        idx_r = rpos[local_ri]
                        hv = h_buf[idx_r]
                        if hv > 0.0
                            _, ev = frexp(hv)
                            ef = ev + h_exp_buf[idx_r]
                            ef > max_he && (max_he = ef)
                        end
                    end
                end
                for oi in 1:n_out
                    w = 0.0
                    if max_he > typemin(Int)
                        for local_ri in grp.outcome_rx_groups[oi]
                            idx_r = rpos[local_ri]
                            hv = h_buf[idx_r]
                            if hv > 0.0
                                mv, ev = frexp(hv)
                                w += ldexp(mv, ev + h_exp_buf[idx_r] - max_he)
                            end
                        end
                    end
                    outcome_w[oi] = w
                end
                out_idx = draw_categorical(noise, @view(outcome_w[1:n_out]), eid, 1, 1)
            end
            rxs_oi = grp.outcome_rx_groups[out_idx]
            fired_rx = if length(rxs_oi) > 1 && ((CF !== Nothing && cflow.jump_affect! !== nothing) || save_events)
                if !h_eval_done
                    _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t,
                                          driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                                          cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                                          inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp;
                                          h_exp = h_exp_buf, gh_exp = gh_exp_buf)
                end
                rpos = grp_rx_pos[g_star]
                _pick_fired_rx(noise, grp, rxs_oi, rpos, h_buf, eid, out_idx, h_exp_buf)
            else
                grp.rx_idxs[rxs_oi[1]]
            end
            if has_het_inf && inf_dists[grp.src_sp] !== nothing && !_has_kernel(kernel_vec, grp.src_sp)
                w_old = pop!(driven_inf_weights[grp.src_sp], eid, 1.0)
                _sub_u_eff_exact!(u_eff, grp.src_sp, u[grp.src_sp] - 1, w_old, event_heap, absorbing_occ, driven_inf_weights, nothing, nothing, u_eff_exp)
            end
            if has_kernels && _has_kernel(kernel_vec, grp.src_sp)
                _remove_active_infective!(active_inf_pool, eid)
                pop!(driven_inf_weights[grp.src_sp], eid, 1.0)
            end
            net = grp.outcome_nets[out_idx]
            dest = grp.outcome_dests[out_idx]
            _checked_apply_net!(u, net)
            state_changed = true
            if CF !== Nothing && cflow.jump_affect! !== nothing
                cflow.jump_affect!(xc, u, fired_rx, t)
            end

            if dest !== nothing
                if is_auto[dest]
                    spec = auto_exits_vec[dest]
                    has_k_dest = _has_kernel(kernel_vec, dest)
                    if !has_het_inf
                        ι = 1.0
                    else
                        d_inf = inf_dists[dest]
                        if d_inf === nothing
                            ι = 1.0
                        else
                            ι = draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                            if !has_k_dest
                                u_eff_exp === nothing ? (u_eff[dest] += ι) : _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                            end
                        end
                    end
                    if has_k_dest
                        _add_active_infective!(active_inf_pool, eid, dest, t, 0.0, ι)
                    end
                    if !_is_auto_spec_inactive(spec)
                        τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, eid, 1, t)
                        if isfinite(τ)
                            st.ev_seq += 1
                            push!(event_heap, _AutoEvent(t + τ, st.ev_seq, eid, dest, u_next, rx_next, 1, ι, t, 0.0, t + τ, st.cur_epoch))
                        elseif track_absorbing[dest]
                            push!(absorbing_occ[dest], (eid, ι, t, 0.0, 1, st.cur_epoch))
                        end
                    elseif track_absorbing[dest]
                        push!(absorbing_occ[dest], (eid, ι, t, 0.0, 1, st.cur_epoch))
                    end
                elseif use_pools
                    dest_c = driven_to_class_vec[dest]
                    if dest_c != 0
                        p_dc = pools[dest_c]
                        if !is_aggregate_inverter || p_dc.track_active_list || any(!isnothing, p_dc.group_thresh_dists)
                            eid_d = _insert_reentrant!(p_dc, Λ, groups_by_class[dest_c], noise;
                                                       total_Λ = total_Λ, Λ_val = Λ_val, Λ_exp = Λ_exp)
                            has_k_d = _has_kernel(kernel_vec, dest)
                            d_inf_d = has_het_inf ? inf_dists[dest] : nothing
                            if d_inf_d !== nothing || has_k_d
                                ι_d = d_inf_d === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf_d, eid_d, dest, 1)
                                driven_inf_weights[dest][eid_d] = ι_d
                                if d_inf_d !== nothing && !has_k_d
                                    u_eff_exp === nothing ? (u_eff[dest] += ι_d) : _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι_d)
                                end
                                if has_k_d
                                    _add_active_infective!(active_inf_pool, eid_d, dest, t, 0.0, ι_d)
                                end
                            end
                        end
                    end
                end
            end

        elseif event_kind === :entry
            r_idx = entry_rxs[e_star]
            fired_rx = r_idx
            rx = reactions[r_idx]
            _checked_apply_net!(u, rx.net)
            state_changed = true
            if !is_aggregate_inverter
                entry_fire_idx[e_star] += 1
                entry_residuals[e_star] = draw_exp(noise, LANE_CHANNEL, r_idx, 0, entry_fire_idx[e_star])
            end
            if CF !== Nothing && cflow.jump_affect! !== nothing
                cflow.jump_affect!(xc, u, fired_rx, t)
            end
            dest = sc.reaction_dests[r_idx]
            if dest !== nothing
                dest_c = driven_to_class_vec[dest]
                if use_pools && dest_c != 0
                    p_dc = pools[dest_c]
                    if !is_aggregate_inverter || p_dc.track_active_list || any(!isnothing, p_dc.group_thresh_dists)
                        eid_d = _insert_reentrant!(p_dc, Λ, groups_by_class[dest_c], noise;
                                                   total_Λ = total_Λ, Λ_val = Λ_val, Λ_exp = Λ_exp)
                        has_k_d = _has_kernel(kernel_vec, dest)
                        d_inf_d = has_het_inf ? inf_dists[dest] : nothing
                        if d_inf_d !== nothing || has_k_d
                            ι_d = d_inf_d === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf_d, eid_d, dest, 1)
                            driven_inf_weights[dest][eid_d] = ι_d
                            if d_inf_d !== nothing && !has_k_d
                                u_eff_exp === nothing ? (u_eff[dest] += ι_d) : _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι_d)
                            end
                            if has_k_d
                                _add_active_infective!(active_inf_pool, eid_d, dest, t, 0.0, ι_d)
                            end
                        end
                    end
                elseif is_auto[dest]
                    st.entry_agent_seq += 1
                    eid = pack_entity_id(20000, st.entry_agent_seq)
                    fired_eid = eid
                    spec = auto_exits_vec[dest]
                    has_k_dest = _has_kernel(kernel_vec, dest)
                    if !has_het_inf
                        ι = 1.0
                    else
                        d_inf = inf_dists[dest]
                        if d_inf === nothing
                            ι = 1.0
                        else
                            ι = draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                            if !has_k_dest
                                u_eff_exp === nothing ? (u_eff[dest] += ι) : _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                            end
                        end
                    end
                    if has_k_dest
                        _add_active_infective!(active_inf_pool, eid, dest, t, 0.0, ι)
                    end
                    if !_is_auto_spec_inactive(spec)
                        τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, eid, 1, t)
                        if isfinite(τ)
                            st.ev_seq += 1
                            push!(event_heap, _AutoEvent(t + τ, st.ev_seq, eid, dest, u_next, rx_next, 1, ι, t, 0.0, t + τ, st.cur_epoch))
                        elseif track_absorbing[dest]
                            push!(absorbing_occ[dest], (eid, ι, t, 0.0, 1, st.cur_epoch))
                        end
                    elseif track_absorbing[dest]
                        push!(absorbing_occ[dest], (eid, ι, t, 0.0, 1, st.cur_epoch))
                    end
                end
            end

        else
            # event_kind === :limit -> scheduled intervention, autonomous event, saveat xc snapshot, time breakpoint, or t_end
            if st.iv_cursor <= length(ivs) && t_iv <= t_end && t_iv <= t_auto && t_iv <= t_save && t_iv <= t_bp
                if n_xc > 0
                    push!(xc_ts, t)
                    push!(xc_vals, copy(xc))
                end
                return true  # pause for ScheduledIntervention parameter update
            elseif !isempty(event_heap) && t_auto <= t_end && t_auto <= t_save && t_auto <= t_bp
                if st.n_events >= maxevents
                    if save_grid !== nothing
                        while st.save_cursor <= length(save_grid) && save_grid[st.save_cursor] <= t
                            push!(ts, save_grid[st.save_cursor])
                            push!(us, copy(u))
                            st.save_cursor += 1
                        end
                        if isempty(ts) || ts[end] < t
                            push!(ts, t)
                            push!(us, copy(u))
                        end
                    end
                    st.retcode = SciMLBase.ReturnCode.MaxIters
                    return false
                end
                ev = pop!(event_heap)
                fired_rx = ev.rx_idx
                fired_eid = ev.entity_id
                fired_enter = ev.enter_time - ev.init_age
                fired_init_age = ev.init_age
                rx = reactions[fired_rx]
                _checked_apply_net!(u, rx.net)
                state_changed = true
                if has_het_inf && inf_dists[ev.src_u] !== nothing && !_has_kernel(kernel_vec, ev.src_u)
                    _sub_u_eff_exact!(u_eff, ev.src_u, u[ev.src_u], ev.infectivity, event_heap, absorbing_occ, driven_inf_weights, nothing, nothing, u_eff_exp)
                end
                if has_kernels
                    _remove_active_infective!(active_inf_pool, ev.entity_id)
                end
                if CF !== Nothing && cflow.jump_affect! !== nothing
                    cflow.jump_affect!(xc, u, fired_rx, t)
                end
                dest = ev.dest_v
                if dest != 0
                    if is_auto[dest]
                        spec = auto_exits_vec[dest]
                        has_k_dest = _has_kernel(kernel_vec, dest)
                        if !has_het_inf
                            ι = 1.0
                        else
                            d_inf = inf_dists[dest]
                            if d_inf === nothing
                                ι = 1.0
                            else
                                ι = draw_from_dist(noise, LANE_HET_INF, d_inf, ev.entity_id, dest, 1)
                                if !has_k_dest
                                    u_eff_exp === nothing ? (u_eff[dest] += ι) : _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                                end
                            end
                        end
                        if has_k_dest
                            _add_active_infective!(active_inf_pool, ev.entity_id, dest, t, 0.0, ι)
                        end
                        if !_is_auto_spec_inactive(spec)
                            next_hop = ev.hop_step + 1
                            τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, ev.entity_id, next_hop, t)
                            if isfinite(τ)
                                st.ev_seq += 1
                                push!(event_heap, _AutoEvent(t + τ, st.ev_seq, ev.entity_id, dest, u_next, rx_next, next_hop, ι, t, 0.0, t + τ, st.cur_epoch))
                            elseif track_absorbing[dest]
                                push!(absorbing_occ[dest], (ev.entity_id, ι, t, 0.0, next_hop, st.cur_epoch))
                            end
                        elseif track_absorbing[dest]
                            push!(absorbing_occ[dest], (ev.entity_id, ι, t, 0.0, ev.hop_step + 1, st.cur_epoch))
                        end
                    elseif use_pools
                        dest_c = driven_to_class_vec[dest]
                        if dest_c != 0
                            p_dc = pools[dest_c]
                            if !is_aggregate_inverter || p_dc.track_active_list || any(!isnothing, p_dc.group_thresh_dists)
                                eid_d = _insert_reentrant!(p_dc, Λ, groups_by_class[dest_c], noise;
                                                           total_Λ = total_Λ, Λ_val = Λ_val, Λ_exp = Λ_exp)
                                has_k_d = _has_kernel(kernel_vec, dest)
                                d_inf_d = has_het_inf ? inf_dists[dest] : nothing
                                if d_inf_d !== nothing || has_k_d
                                    ι_d = d_inf_d === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf_d, eid_d, dest, 1)
                                    driven_inf_weights[dest][eid_d] = ι_d
                                    if d_inf_d !== nothing && !has_k_d
                                        u_eff_exp === nothing ? (u_eff[dest] += ι_d) : _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι_d)
                                    end
                                    if has_k_d
                                        _add_active_infective!(active_inf_pool, eid_d, dest, t, 0.0, ι_d)
                                    end
                                end
                            end
                        end
                    end
                end
            elseif n_xc > 0 && save_grid !== nothing && st.save_cursor <= length(save_grid) && t_save < t_end && t_save <= t_bp
                push!(xc_ts, t)
                push!(xc_vals, copy(xc))
                t_sv_flush = max(t, t_save)
                while st.save_cursor <= length(save_grid) && save_grid[st.save_cursor] <= t_sv_flush
                    push!(ts, save_grid[st.save_cursor])
                    push!(us, copy(u))
                    st.save_cursor += 1
                end
                if t_save == t_bp
                    st.thin_active = false
                    st.chv_pr_active = false
                end
                continue
            elseif t_bp < t_end
                st.thin_active = false
                st.chv_pr_active = false
                continue
            else
                if n_xc > 0 && (isempty(xc_ts) || xc_ts[end] < t)
                    push!(xc_ts, t)
                    push!(xc_vals, copy(xc))
                end
                if save_grid !== nothing
                    while st.save_cursor <= length(save_grid)
                        push!(ts, save_grid[st.save_cursor])
                        push!(us, copy(u))
                        st.save_cursor += 1
                    end
                elseif ts[end] < t_end
                    push!(ts, t_end)
                    push!(us, copy(u))
                end
                return false
            end
        end

        if state_changed
            st.thin_active = false
            st.chv_pr_active = false
            st.n_events += 1
            if n_xc > 0
                push!(xc_ts, t)
                push!(xc_vals, copy(xc))
            end
            if save_events
                push!(ev_times::Vector{Float64}, t)
                push!(ev_rxs::Vector{Int}, fired_rx)
                push!(ev_eids::Vector{UInt64}, fired_eid)
                push!(ev_enters::Vector{Float64}, fired_enter)
                push!(ev_init_ages::Vector{Float64}, fired_init_age)
            end
            if save_grid === nothing
                push!(ts, t)
                push!(us, copy(u))
            end
        end
    end

    return false
end

function _find_rx_dist_at(spec::Union{Nothing, CompiledAutonomousExit}, rx_idx::Int,
                          t_enter::Float64)::Union{Nothing, UnivariateDistribution}
    spec === nothing && return nothing
    pol = spec.policy
    if pol === :markov || pol === :competing
        @inbounds for k in eachindex(spec.rx_idxs)
            if spec.rx_idxs[k] == rx_idx
                if spec.has_time_dep && k <= length(spec.dist_time_dep) && spec.dist_time_dep[k]
                    return _eval_dist_at(spec.dist_fns[k], spec.p_sym, t_enter, true)
                end
                return spec.dists[k]
            end
        end
    elseif pol === :branching
        @inbounds for k in eachindex(spec.branch_rx_idxs)
            if spec.branch_rx_idxs[k] == rx_idx
                return spec.branch_dists[k]
            end
        end
    elseif pol === :composite
        @inbounds for k in eachindex(spec.branch_rx_idxs)
            if spec.branch_rx_idxs[k] == rx_idx
                return spec.branch_dists[k]
            end
        end
        @inbounds for k in eachindex(spec.ext_rx_idxs)
            if spec.ext_rx_idxs[k] == rx_idx
                if spec.has_time_dep && k <= length(spec.ext_time_dep) && spec.ext_time_dep[k]
                    return _eval_dist_at(spec.ext_dist_fns[k], spec.p_sym, t_enter, true)
                end
                return spec.ext_dists[k]
            end
        end
    end
    return nothing
end

function _auto_specs_equal(a::Union{Nothing, CompiledAutonomousExit},
                           b::Union{Nothing, CompiledAutonomousExit})::Bool
    a === b && return true
    (a === nothing || b === nothing) && return false
    a.policy === b.policy || return false
    a.rx_idxs == b.rx_idxs || return false
    a.dest_idxs == b.dest_idxs || return false
    a.rates == b.rates || return false
    a.dists == b.dists || return false
    a.total_rate == b.total_rate || return false
    a.branch_rx_idxs == b.branch_rx_idxs || return false
    a.branch_dest_idxs == b.branch_dest_idxs || return false
    a.branch_probs == b.branch_probs || return false
    a.branch_dists == b.branch_dists || return false
    a.ext_rx_idxs == b.ext_rx_idxs || return false
    a.ext_dest_idxs == b.ext_dest_idxs || return false
    a.ext_dists == b.ext_dists || return false
    a.has_time_dep == b.has_time_dep || return false
    if a.has_time_dep && a.p_sym != b.p_sym
        return false
    end
    return true
end

@inline function _draw_cat_carry(noise::AbstractSellkeNoise, weights::AbstractVector{Float64},
                                 eid::UInt64, iv_seq::Int, salt::Int)::Int
    n = length(weights)
    n <= 1 && return 1
    tot = 0.0
    @inbounds for k in 1:n
        w = weights[k]
        w > 0.0 && (tot += w)
    end
    tot <= 0.0 && return 1
    u = draw_uniform(noise, LANE_CARRY, eid, salt, iv_seq) * tot
    acc = 0.0
    last_pos = 1
    @inbounds for k in 1:n
        w = weights[k]
        w > 0.0 || continue
        last_pos = k
        acc += w
        if u <= acc
            return k
        end
    end
    return last_pos
end

@inline function _dequantize_discrete_dwell(d_old::UnivariateDistribution, a::Float64, τ_old::Float64,
                                            dt::Float64, dwell_rounding::Symbol,
                                            noise::AbstractSellkeNoise, eid::UInt64, salt::Int, iv_seq::Int)::Float64
    (d_old isa Distributions.Dirac || d_old isa Distributions.DiscreteUnivariateDistribution) && return τ_old
    lo_τ, hi_τ = if dwell_rounding === :ceil
        (max(a, τ_old - dt), τ_old)
    elseif dwell_rounding === :round
        (max(a, τ_old - 0.5 * dt), τ_old + 0.5 * dt)
    else
        (max(a, τ_old), τ_old + dt)
    end
    hi_τ <= lo_τ && return τ_old
    u_deq = draw_uniform(noise, LANE_CARRY, eid, salt + 300, iv_seq)
    if d_old isa Distributions.Exponential
        rate = inv(Float64(Distributions.scale(d_old)))
        span = hi_τ - lo_τ
        x = rate * span
        return x < 1e-12 ? (lo_τ + u_deq * span) : (lo_τ - log1p(-u_deq * (-expm1(-x))) / rate)
    end
    f_lo = Float64(Distributions.cdf(d_old, lo_τ))
    f_hi = Float64(Distributions.cdf(d_old, hi_τ))
    if isfinite(f_lo) && isfinite(f_hi) && f_hi > f_lo + 1e-15
        q_val = try
            Float64(Distributions.quantile(d_old, clamp(f_lo + u_deq * (f_hi - f_lo), 0.0, prevfloat(1.0))))
        catch
            NaN
        end
        if isfinite(q_val)
            return clamp(q_val, lo_τ, hi_τ)
        end
    end
    return lo_τ + u_deq * (hi_τ - lo_τ)
end

@inline function _carry_dist_eval(d_old::UnivariateDistribution, d_new::UnivariateDistribution,
                                  a::Float64, τ_old::Float64,
                                  noise::AbstractSellkeNoise, eid::UInt64, salt::Int, iv_seq::Int;
                                  dt::Union{Nothing, Float64} = nothing,
                                  dwell_rounding::Symbol = :ceil)::Float64
    τ_eff = dt === nothing ? τ_old :
            _dequantize_discrete_dwell(d_old, a, τ_old, dt, dwell_rounding, noise, eid, salt, iv_seq)
    if _dist_has_atoms(d_old)
        u_c = draw_uniform(noise, LANE_CARRY, eid, salt, iv_seq)
        return carry_conditional_residual(d_old, d_new, a, τ_eff; u_carry = u_c)
    end
    return carry_conditional_residual(d_old, d_new, a, τ_eff)
end

@inline function _log_branch_surv_weights(probs::Vector{Float64}, dists::Vector{UnivariateDistribution}, a::Float64)
    n_b = length(probs)
    lws = Vector{Float64}(undef, n_b)
    max_lw = -Inf
    @inbounds for k in 1:n_b
        pk = probs[k]
        if pk > 0.0
            lc = _safe_logccdf(dists[k], a)
            lw = isfinite(lc) ? (log(pk) + lc) : -Inf
        else
            lw = -Inf
        end
        lws[k] = lw
        if lw > max_lw
            max_lw = lw
        end
    end
    ws = Vector{Float64}(undef, n_b)
    tot_w = 0.0
    if isfinite(max_lw)
        @inbounds for k in 1:n_b
            w = isfinite(lws[k]) ? exp(lws[k] - max_lw) : 0.0
            ws[k] = w
            tot_w += w
        end
    else
        fill!(ws, 0.0)
    end
    return ws, tot_w
end

@inline function _carry_sample_branch_at_age(spec::CompiledAutonomousExit, a::Float64,
                                             noise::AbstractSellkeNoise, eid::UInt64, iv_seq::Int, salt::Int)
    ws, tot_w = _log_branch_surv_weights(spec.branch_probs, spec.branch_dists, a)
    kn = if tot_w > 0.0
        _draw_cat_carry(noise, ws, eid, iv_seq, salt)
    else
        _draw_cat_carry(noise, spec.branch_probs, eid, iv_seq, salt)
    end
    d_k = spec.branch_dists[kn]
    rem = isfinite(_safe_logccdf(d_k, a)) ?
          sample_conditional_residual(noise, d_k, a, LANE_CARRY, eid, salt + 20 + kn, iv_seq) :
          0.0
    return (a + rem, _dest_to_int(spec.branch_dest_idxs[kn]), spec.branch_rx_idxs[kn])
end

@inline function _has_surv_ge(d::UnivariateDistribution, age::Float64)::Bool
    if d isa Dirac
        return age <= Float64(d.value)
    elseif _dist_has_atoms(d)
        return isfinite(_safe_logccdf(d, age)) || (_atom_prob_comp(d, age) > 0.0) ||
               (d isa DiscreteUnivariateDistribution && isfinite(Float64(Distributions.logpdf(d, age))))
    else
        return isfinite(_safe_logccdf(d, age))
    end
end

function _carry_event_heap(event_heap::BinaryMinHeap{_AutoEvent},
                           old_specs::Vector{Union{Nothing, CompiledAutonomousExit}},
                           new_specs::Vector{Union{Nothing, CompiledAutonomousExit}},
                           t_iv::Float64,
                           noise::AbstractSellkeNoise,
                           iv_seq::Int;
                           dt::Union{Nothing, Float64} = nothing,
                           dwell_rounding::Symbol = :ceil,
                           hazard_mode::Symbol = :exp_survival)
    return _carry_event_heap(event_heap,
                             Vector{Vector{Union{Nothing, CompiledAutonomousExit}}}([old_specs, new_specs]),
                             2, t_iv, noise, iv_seq;
                             dt = dt, dwell_rounding = dwell_rounding, hazard_mode = hazard_mode)
end

function _find_rx_enable_time(epoch_specs::Vector{Vector{Union{Nothing, CompiledAutonomousExit}}},
                              epoch_times::Union{Nothing, Vector{Float64}},
                              ev_ep::Int, src_u::Int, rx_k::Int, t_birth::Float64)::Float64
    epoch_times === nothing && return t_birth
    e_first = ev_ep
    while e_first > 1
        sp_prev = epoch_specs[e_first - 1][src_u]
        if _find_rx_dist_at(sp_prev, rx_k, t_birth) === nothing
            break
        end
        e_first -= 1
    end
    e_first == 1 && return t_birth
    return max(t_birth, epoch_times[e_first])
end

function _carry_event_heap(event_heap::BinaryMinHeap{_AutoEvent},
                           epoch_specs::Vector{Vector{Union{Nothing, CompiledAutonomousExit}}},
                           cur_epoch::Int,
                           t_iv::Float64,
                           noise::AbstractSellkeNoise,
                           iv_seq::Int;
                           dt::Union{Nothing, Float64} = nothing,
                           dwell_rounding::Symbol = :ceil,
                           hazard_mode::Symbol = :exp_survival,
                           epoch_times::Union{Nothing, Vector{Float64}} = nothing)
    new_specs = epoch_specs[cur_epoch]
    vt = event_heap.valtree
    out = _AutoEvent[]
    dropped_occ = Tuple{Int, UInt64, Float64, Float64, Float64, Int, Int}[]
    sizehint!(out, length(vt))

    # Precompute Markov :probability carry weights once per compartment / (epoch, compartment)
    prob_new_cache = (dt !== nothing && hazard_mode === :probability) ?
        Dict{Int, Tuple{Vector{Float64}, Float64, Int, Int}}() : nothing
    prob_old_cache = (dt !== nothing && hazard_mode === :probability) ?
        Dict{Tuple{Int, Int}, Tuple{Float64, Bool}}() : nothing

    @inbounds for i in eachindex(vt)
        ev = vt[i]
        ev_ep = clamp(ev.spec_epoch, 1, length(epoch_specs))
        old_sp = epoch_specs[ev_ep][ev.src_u]
        new_sp = new_specs[ev.src_u]
        if new_sp === nothing || new_sp.policy === :absorbing
            # All autonomous exits for this compartment were switched off -> move to absorbing pool
            push!(dropped_occ, (ev.src_u, ev.entity_id, ev.infectivity, ev.enter_time, ev.init_age, ev.hop_step, cur_epoch))
            continue
        end
        if old_sp !== nothing && _auto_specs_equal(old_sp, new_sp)
            push!(out, ev)
            continue
        end
        prev_sp = cur_epoch > 1 ? epoch_specs[cur_epoch - 1][ev.src_u] : nothing
        if prev_sp !== nothing && _auto_specs_equal(prev_sp, new_sp)
            push!(out, ev)
            continue
        end
        t_birth = ev.enter_time - ev.init_age
        a = max(0.0, t_iv - t_birth)
        τ_old = max(a, ev.time - t_birth)
        rem_old = max(0.0, τ_old - a)

        if old_sp !== nothing && old_sp.policy === :markov && new_sp.policy === :markov
            if dt !== nothing && hazard_mode === :probability
                K_new = length(new_sp.rates)
                nc = get!(prob_new_cache::Dict{Int, Tuple{Vector{Float64}, Float64, Int, Int}}, ev.src_u) do
                    n_o = 0
                    f_o = 0
                    tot_l = 0.0
                    lw = Vector{Float64}(undef, K_new)
                    for j in 1:K_new
                        pj = new_sp.rates[j]
                        (0.0 <= pj <= 1.0) || throw(DomainError(pj, "SellkeDiscrete(hazard_mode=:probability): exit probability must lie in [0, 1]; got $pj."))
                        if pj == 1.0
                            n_o += 1
                            f_o == 0 && (f_o = j)
                            lw[j] = 0.0
                        elseif pj > 0.0
                            lj = -log1p(-pj)
                            lw[j] = lj
                            tot_l += lj
                        else
                            lw[j] = 0.0
                        end
                    end
                    (lw, tot_l, n_o, f_o)
                end
                λ_weights, new_λ_tot, n_ones, first_one = nc
                if n_ones > 0
                    chosen_k = if n_ones == 1
                        first_one
                    else
                        pick_idx = min(n_ones, floor(Int, draw_uniform(noise, LANE_CARRY, ev.entity_id, 500, iv_seq) * n_ones) + 1)
                        seen = 0
                        ck = first_one
                        for j in 1:K_new
                            if new_sp.rates[j] == 1.0
                                seen += 1
                                if seen == pick_idx
                                    ck = j
                                    break
                                end
                            end
                        end
                        ck
                    end
                    push!(out, _AutoEvent(t_iv + dt, ev.seq, ev.entity_id, ev.src_u,
                                          _dest_to_int(new_sp.dest_idxs[chosen_k]), new_sp.rx_idxs[chosen_k],
                                          ev.hop_step, ev.infectivity, ev.enter_time, ev.init_age, t_iv + dt, cur_epoch))
                    continue
                elseif new_λ_tot <= 0.0
                    push!(dropped_occ, (ev.src_u, ev.entity_id, ev.infectivity, ev.enter_time, ev.init_age, ev.hop_step, cur_epoch))
                    continue
                end
                oc = get!(prob_old_cache::Dict{Tuple{Int, Int}, Tuple{Float64, Bool}}, (ev_ep, ev.src_u)) do
                    ol = 0.0
                    oh = false
                    for pj in old_sp.rates
                        if pj >= 1.0
                            oh = true
                        elseif pj > 0.0
                            ol += -log1p(-pj)
                        end
                    end
                    (ol, oh)
                end
                old_λ_tot, old_had_one = oc
                t_new, t_new_raw = if old_had_one || old_λ_tot <= 0.0
                    e_new = draw_exp(noise, LANE_CARRY, ev.entity_id, 520, iv_seq)
                    raw_steps = e_new / new_λ_tot
                    τ_raw = isfinite(raw_steps) ? (raw_steps * dt) : (isfinite(e_new) ? exp(log(e_new) - log(new_λ_tot) + log(dt)) : Inf)
                    τ_d = (isfinite(raw_steps) && raw_steps < ldexp(1.0, 53)) ? (max(1.0, ceil(raw_steps - 1e-12)) * dt) : τ_raw
                    isfinite(τ_d) || (τ_d = τ_raw)
                    (t_iv + τ_d, t_iv + τ_raw)
                else
                    # Conditionally de-quantize discrete Geometric(p_old) step count m -> exact Exponential(dt / old_λ_tot)
                    q_old = rem_old / dt
                    if !isfinite(q_old) || q_old >= ldexp(1.0, 53)
                        τ_raw = rem_old > 0.0 ? exp(log(rem_old) + log(old_λ_tot) - log(new_λ_tot)) : 0.0
                        τ_d = τ_raw <= 0.0 ? dt : _quantize_dwell_to_grid(τ_raw, dt, :ceil)
                        (t_iv + τ_d, t_iv + τ_raw)
                    else
                        m_old = max(1.0, round(q_old))
                        u_deq = draw_uniform(noise, LANE_CARRY, ev.entity_id, 540, iv_seq)
                        p_old_step = -expm1(-old_λ_tot)
                        frac = old_λ_tot < 1e-12 ? u_deq : (-log1p(-u_deq * p_old_step) / old_λ_tot)
                        rem_cont_steps = (m_old - 1.0) + frac
                        λ_rat = old_λ_tot / new_λ_tot
                        rem_new_steps = (isfinite(λ_rat) && λ_rat > 0.0) ? (rem_cont_steps * λ_rat) :
                                        (rem_cont_steps > 0.0 ? exp(log(rem_cont_steps) + log(old_λ_tot) - log(new_λ_tot)) : 0.0)
                        τ_raw = isfinite(rem_new_steps) ? (rem_new_steps * dt) :
                                (rem_cont_steps > 0.0 ? exp(log(rem_cont_steps) + log(old_λ_tot) - log(new_λ_tot) + log(dt)) : 0.0)
                        τ_d = (isfinite(rem_new_steps) && rem_new_steps < ldexp(1.0, 53)) ? (max(1.0, ceil(rem_new_steps - 1e-12)) * dt) : τ_raw
                        isfinite(τ_d) || (τ_d = τ_raw)
                        (t_iv + τ_d, t_iv + τ_raw)
                    end
                end
                chosen_k = K_new == 1 ? 1 : _draw_cat_carry(noise, λ_weights, ev.entity_id, iv_seq, 500)
                push!(out, _AutoEvent(t_new, ev.seq, ev.entity_id, ev.src_u,
                                      _dest_to_int(new_sp.dest_idxs[chosen_k]), new_sp.rx_idxs[chosen_k],
                                      ev.hop_step, ev.infectivity, ev.enter_time, ev.init_age, t_new_raw, cur_epoch))
            else
                if new_sp.total_rate <= 0.0
                    push!(dropped_occ, (ev.src_u, ev.entity_id, ev.infectivity, ev.enter_time, ev.init_age, ev.hop_step, cur_epoch))
                    continue
                end
                rem_cont = if dt === nothing
                    rem_old
                else
                    # Markov :exp_survival draws ALWAYS use :ceil quantization (exact Geometric step law),
                    # regardless of `dwell_rounding`, so conditionally de-quantize inside the :ceil bin.
                    u_deq = draw_uniform(noise, LANE_CARRY, ev.entity_id, 540, iv_seq)
                    lo_r = max(0.0, rem_old - dt)
                    hi_r = max(dt, rem_old)
                    span = hi_r - lo_r
                    x_r = old_sp.total_rate * span
                    x_r < 1e-12 ? (lo_r + u_deq * span) : (lo_r - log1p(-u_deq * (-expm1(-x_r))) / old_sp.total_rate)
                end
                rate_ratio = old_sp.total_rate / new_sp.total_rate
                rem_new = (isfinite(rate_ratio) && rate_ratio > 0.0) ? (rem_cont * rate_ratio) :
                          (rem_cont > 0.0 ? exp(log(rem_cont) + log(old_sp.total_rate) - log(new_sp.total_rate)) : 0.0)
                chosen_k = if length(new_sp.rx_idxs) == 1
                    1
                else
                    _draw_cat_carry(noise, new_sp.rates, ev.entity_id, iv_seq, 500)
                end
                new_dest = _dest_to_int(new_sp.dest_idxs[chosen_k])
                new_rx = new_sp.rx_idxs[chosen_k]
                t_new = dt === nothing ? (t_iv + rem_new) :
                        (t_iv + (rem_new == 0.0 ? dt : _quantize_dwell_to_grid(rem_new, dt, :ceil)))
                push!(out, _AutoEvent(t_new, ev.seq, ev.entity_id, ev.src_u, new_dest,
                                      new_rx, ev.hop_step, ev.infectivity, ev.enter_time, ev.init_age, t_iv + rem_new, cur_epoch))
            end

        elseif new_sp.policy === :competing || new_sp.policy === :markov
            # Exact competing-risk quantile carry using the unquantized latent winning time `ev.raw_time`
            # and first-index tie-breaking priority: lower-priority losers (`old_k > old_win_k`) survived `>= τ`,
            # higher-priority losers (`old_k < old_win_k`) survived strictly `> τ`.
            τ_old_exact = max(a, ev.raw_time - t_birth)
            old_is_comp = old_sp !== nothing && (old_sp.policy === :competing || old_sp.policy === :markov)
            old_win_k = old_is_comp ? something(findfirst(==(ev.rx_idx), old_sp.rx_idxs), 0) : 0
            best_τ = Inf
            best_dest = 0
            best_rx = 0
            for (kn, rx_k) in enumerate(new_sp.rx_idxs)
                t_en_k = _find_rx_enable_time(epoch_specs, epoch_times, ev_ep, ev.src_u, rx_k, t_birth)
                d_old_k = _find_rx_dist_at(old_sp, rx_k, t_en_k)
                t_eval_new = d_old_k === nothing ? t_iv : t_en_k
                d_new_k = (new_sp.has_time_dep && kn <= length(new_sp.dist_time_dep) && new_sp.dist_time_dep[kn]) ?
                          _eval_dist_at(new_sp.dist_fns[kn], new_sp.p_sym, t_eval_new, true) :
                          new_sp.dists[kn]
                τ_cand = if rx_k == ev.rx_idx && d_old_k !== nothing
                    if t_en_k > t_birth
                        a_k = max(0.0, t_iv - t_en_k)
                        τ_k = max(a_k, ev.raw_time - t_en_k)
                        (t_en_k - t_birth) + _carry_dist_eval(d_old_k, d_new_k, a_k, τ_k, noise, ev.entity_id, 700 + kn, iv_seq)
                    else
                        _carry_dist_eval(d_old_k, d_new_k, a, τ_old_exact, noise, ev.entity_id, 700 + kn, iv_seq)
                    end
                elseif d_old_k !== nothing
                    old_k = old_is_comp ? something(findfirst(==(rx_k), old_sp.rx_idxs), 0) : 0
                    loser_inclusive = (old_win_k > 0 && old_k > old_win_k) ||
                                      (old_sp !== nothing && old_sp.policy === :composite &&
                                       (findfirst(==(ev.rx_idx), old_sp.branch_rx_idxs) !== nothing ||
                                        (begin
                                            we = something(findfirst(==(ev.rx_idx), old_sp.ext_rx_idxs), 0)
                                            ke = something(findfirst(==(rx_k), old_sp.ext_rx_idxs), 0)
                                            we > 0 && ke > we
                                        end)))
                    age_win_k = max(0.0, ev.raw_time - t_en_k)
                    a_k = max(0.0, t_iv - t_en_k)
                    can_surv = loser_inclusive ? _has_surv_ge(d_old_k, age_win_k) :
                               isfinite(_safe_logccdf(d_old_k, age_win_k))
                    if can_surv
                        rem_loser = sample_conditional_residual(noise, d_old_k, age_win_k, LANE_CARRY, ev.entity_id, kn, iv_seq;
                                                                inclusive = loser_inclusive)
                        (t_en_k - t_birth) + _carry_dist_eval(d_old_k, d_new_k, a_k, age_win_k + rem_loser, noise, ev.entity_id, 740 + kn, iv_seq)
                    else
                        Inf
                    end
                else
                    # Brand-new competing exit enabled at t_iv
                    a + draw_from_dist(noise, LANE_CARRY, d_new_k, ev.entity_id, kn, iv_seq)
                end
                if τ_cand < best_τ
                    best_τ = τ_cand
                    best_dest = _dest_to_int(new_sp.dest_idxs[kn])
                    best_rx = rx_k
                end
            end
            if isfinite(best_τ)
                t_raw_new = max(t_iv, t_birth + best_τ)
                t_new = if dt === nothing
                    t_raw_new
                else
                    rem_new = max(0.0, best_τ - a)
                    eff_r = new_sp.policy === :markov ? :ceil : dwell_rounding
                    t_iv + (rem_new == 0.0 ? (new_sp.policy === :markov ? dt : 0.0) : _quantize_dwell_to_grid(rem_new, dt, eff_r))
                end
                push!(out, _AutoEvent(t_new, ev.seq, ev.entity_id, ev.src_u, best_dest,
                                      best_rx, ev.hop_step, ev.infectivity, ev.enter_time, ev.init_age, t_raw_new, cur_epoch))
            else
                push!(dropped_occ, (ev.src_u, ev.entity_id, ev.infectivity, ev.enter_time, ev.init_age, ev.hop_step, cur_epoch))
            end

        elseif new_sp.policy === :branching || new_sp.policy === :composite
            # 1. Carry or conditionally reconstruct the internal @branch clock using exact latent `ev.raw_time`
            τ_old_exact = max(a, ev.raw_time - t_birth)
            kb_new = findfirst(==(ev.rx_idx), new_sp.branch_rx_idxs)
            kb_old = (old_sp !== nothing && (old_sp.policy === :branching || old_sp.policy === :composite)) ?
                     findfirst(==(ev.rx_idx), old_sp.branch_rx_idxs) : nothing
            best_τ = Inf
            best_dest = 0
            best_rx = 0
            if kb_old !== nothing && kb_new !== nothing
                d_old_b = old_sp.branch_dists[kb_old]
                d_new_b = new_sp.branch_dists[kb_new]
                best_τ = _carry_dist_eval(d_old_b, d_new_b, a, τ_old_exact, noise, ev.entity_id, 700, iv_seq)
                best_dest = _dest_to_int(new_sp.branch_dest_idxs[kb_new])
                best_rx = ev.rx_idx
            elseif kb_old !== nothing && kb_new === nothing
                # Previously chosen internal branch was disabled -> redraw surviving branch at age a
                best_τ, best_dest, best_rx = _carry_sample_branch_at_age(new_sp, a, noise, ev.entity_id, iv_seq, 600)
            elseif old_sp !== nothing && (old_sp.policy === :composite || old_sp.policy === :branching) && !isempty(old_sp.branch_rx_idxs)
                # External exit won under old_sp -> internal branch (higher priority) survived strictly past τ_old_exact!
                ws_o, tot_wo = _log_branch_surv_weights(old_sp.branch_probs, old_sp.branch_dists, τ_old_exact)
                if tot_wo > 0.0
                    ko = _draw_cat_carry(noise, ws_o, ev.entity_id, iv_seq, 630)
                    d_old_bo = old_sp.branch_dists[ko]
                    rem_bo = isfinite(_safe_logccdf(d_old_bo, τ_old_exact)) ?
                             sample_conditional_residual(noise, d_old_bo, τ_old_exact, LANE_CARRY, ev.entity_id, 650 + ko, iv_seq) :
                             0.0
                    τ_bo = τ_old_exact + rem_bo
                    rx_bo = old_sp.branch_rx_idxs[ko]
                    kn_mapped = findfirst(==(rx_bo), new_sp.branch_rx_idxs)
                    if kn_mapped !== nothing
                        best_τ = _carry_dist_eval(d_old_bo, new_sp.branch_dists[kn_mapped], a, τ_bo,
                                                  noise, ev.entity_id, 720, iv_seq)
                        best_dest = _dest_to_int(new_sp.branch_dest_idxs[kn_mapped])
                        best_rx = rx_bo
                    else
                        best_τ, best_dest, best_rx = _carry_sample_branch_at_age(new_sp, a, noise, ev.entity_id, iv_seq, 600)
                    end
                else
                    best_τ, best_dest, best_rx = _carry_sample_branch_at_age(new_sp, a, noise, ev.entity_id, iv_seq, 600)
                end
            else
                best_τ, best_dest, best_rx = _carry_sample_branch_at_age(new_sp, a, noise, ev.entity_id, iv_seq, 600)
            end

            # 2. If new_sp is :composite, race the internal branch against all external competing clocks
            if new_sp.policy === :composite
                old_win_ext = (old_sp !== nothing && old_sp.policy === :composite) ?
                              something(findfirst(==(ev.rx_idx), old_sp.ext_rx_idxs), 0) : 0
                old_comp_win = (old_sp !== nothing && (old_sp.policy === :competing || old_sp.policy === :markov)) ?
                               something(findfirst(==(ev.rx_idx), old_sp.rx_idxs), 0) : 0
                for (kn, rx_k) in enumerate(new_sp.ext_rx_idxs)
                    t_en_k = _find_rx_enable_time(epoch_specs, epoch_times, ev_ep, ev.src_u, rx_k, t_birth)
                    d_old_k = _find_rx_dist_at(old_sp, rx_k, t_en_k)
                    t_eval_new = d_old_k === nothing ? t_iv : t_en_k
                    d_new_k = (new_sp.has_time_dep && kn <= length(new_sp.ext_time_dep) && new_sp.ext_time_dep[kn]) ?
                              _eval_dist_at(new_sp.ext_dist_fns[kn], new_sp.p_sym, t_eval_new, true) :
                              new_sp.ext_dists[kn]
                    τ_cand = if rx_k == ev.rx_idx && d_old_k !== nothing
                        if t_en_k > t_birth
                            a_k = max(0.0, t_iv - t_en_k)
                            τ_k = max(a_k, ev.raw_time - t_en_k)
                            (t_en_k - t_birth) + _carry_dist_eval(d_old_k, d_new_k, a_k, τ_k, noise, ev.entity_id, 750 + kn, iv_seq)
                        else
                            _carry_dist_eval(d_old_k, d_new_k, a, τ_old_exact, noise, ev.entity_id, 750 + kn, iv_seq)
                        end
                    elseif d_old_k !== nothing
                        # External clocks have lower priority than internal @branch (`kb_old !== nothing`)
                        # and lower priority than earlier-indexed external clocks (`old_e > old_win_ext`).
                        loser_inclusive = (kb_old !== nothing) ||
                            (old_win_ext > 0 && something(findfirst(==(rx_k), old_sp.ext_rx_idxs), 0) > old_win_ext) ||
                            (old_comp_win > 0 && something(findfirst(==(rx_k), old_sp.rx_idxs), 0) > old_comp_win)
                        age_win_k = max(0.0, ev.raw_time - t_en_k)
                        a_k = max(0.0, t_iv - t_en_k)
                        can_surv = loser_inclusive ? _has_surv_ge(d_old_k, age_win_k) :
                                   isfinite(_safe_logccdf(d_old_k, age_win_k))
                        if can_surv
                            rem_l = sample_conditional_residual(noise, d_old_k, age_win_k, LANE_CARRY, ev.entity_id, 100 + kn, iv_seq;
                                                                inclusive = loser_inclusive)
                            (t_en_k - t_birth) + _carry_dist_eval(d_old_k, d_new_k, a_k, age_win_k + rem_l, noise, ev.entity_id, 780 + kn, iv_seq)
                        else
                            Inf
                        end
                    else
                        a + draw_from_dist(noise, LANE_CARRY, d_new_k, ev.entity_id, 100 + kn, iv_seq)
                    end
                    if τ_cand < best_τ
                        best_τ = τ_cand
                        best_dest = _dest_to_int(new_sp.ext_dest_idxs[kn])
                        best_rx = rx_k
                    end
                end
            end

            if isfinite(best_τ)
                t_raw_new = max(t_iv, t_birth + best_τ)
                t_new = if dt === nothing
                    t_raw_new
                else
                    rem_new = max(0.0, best_τ - a)
                    t_iv + _quantize_dwell_to_grid(rem_new, dt, dwell_rounding)
                end
                push!(out, _AutoEvent(t_new, ev.seq, ev.entity_id, ev.src_u, best_dest,
                                      best_rx, ev.hop_step, ev.infectivity, ev.enter_time, ev.init_age, t_raw_new, cur_epoch))
            else
                push!(dropped_occ, (ev.src_u, ev.entity_id, ev.infectivity, ev.enter_time, ev.init_age, ev.hop_step, cur_epoch))
            end
        else
            push!(dropped_occ, (ev.src_u, ev.entity_id, ev.infectivity, ev.enter_time, ev.init_age, ev.hop_step, cur_epoch))
        end
    end
    return (BinaryMinHeap(out), dropped_occ)
end

@inline function _carry_cured_chronic_dwell(d_old::UnivariateDistribution, d_new::UnivariateDistribution,
                                            a::Float64, noise::AbstractSellkeNoise,
                                            eid::UInt64, salt::Int, iv_seq::Int)::Float64
    p_inf_old = _prob_at_inf(d_old)
    p_inf_new = _prob_at_inf(d_new)
    p_inf_old <= 0.0 && return Inf
    lc_old_a = _safe_logccdf(d_old, a)
    q_old = isfinite(lc_old_a) ? clamp(exp(log(p_inf_old) - lc_old_a), 0.0, 1.0) : 1.0
    q_old <= 0.0 && return Inf
    lc_new_a = _safe_logccdf(d_new, a)
    if !isfinite(lc_new_a)
        # Age `a` already reached/passed the finite support of `d_new` -> exit immediately unless d_new keeps mass at Inf
        return p_inf_new > 0.0 ? Inf : 0.0
    end
    q_new = p_inf_new > 0.0 ? clamp(exp(log(p_inf_new) - lc_new_a), 0.0, 1.0) : 0.0
    u_c = draw_uniform(noise, LANE_CARRY, eid, salt, iv_seq)
    v_surv = u_c * q_old
    if v_surv <= q_new
        return Inf
    end
    target_lc = lc_new_a + log(v_surv)
    if d_new isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d_new)
        ps = Distributions.probs(d_new)
        target_s = exp(target_lc)
        order = sortperm(xs; rev = true)
        acc = p_inf_new
        last_fin = Inf
        for idx in order
            xi = Float64(xs[idx])
            (isfinite(xi) && xi > a) || continue
            pi = Float64(ps[idx])
            pi > 0.0 || continue
            last_fin = xi
            acc += pi
            if acc >= target_s
                return max(0.0, xi - a)
            end
        end
        return isfinite(last_fin) ? max(0.0, last_fin - a) : (p_inf_new > 0.0 ? Inf : 0.0)
    end
    τ_tot = _inv_logccdf_safe(d_new, target_lc)
    return isfinite(τ_tot) ? max(0.0, τ_tot - a) : (p_inf_new > 0.0 ? Inf : 0.0)
end

function _reactivate_or_carry_absorbing_occ!(
    absorbing_occ::Vector{Vector{Tuple{UInt64, Float64, Float64, Float64, Int, Int}}},
    event_heap::BinaryMinHeap{_AutoEvent},
    epoch_specs::Vector{Vector{Union{Nothing, CompiledAutonomousExit}}},
    active_auto::Vector{Int},
    cur_epoch::Int,
    t_cur::Float64,
    carry_autonomous::Bool,
    noise::AbstractSellkeNoise,
    iv_seq::Int,
    st;
    dt::Union{Nothing, Float64} = nothing,
    dwell_rounding::Symbol = :ceil,
    hazard_mode::Symbol = :exp_survival
)
    new_specs = epoch_specs[cur_epoch]
    for u_idx in active_auto
        new_sp = new_specs[u_idx]
        (!_is_auto_spec_inactive(new_sp) && !isempty(absorbing_occ[u_idx])) || continue
        still_abs = Tuple{UInt64, Float64, Float64, Float64, Int, Int}[]
        for (eid_a, ι_a, t_ent_a, init_a, hop_a, occ_ep) in absorbing_occ[u_idx]
            old_sp = epoch_specs[clamp(occ_ep, 1, length(epoch_specs))][u_idx]
            if _auto_specs_equal(old_sp, new_sp)
                push!(still_abs, (eid_a, ι_a, t_ent_a, init_a, hop_a, occ_ep))
                continue
            end
            if _is_auto_spec_inactive(old_sp)
                next_hop = hop_a + 1
                if dt === nothing
                    τ_act, u_next, rx_next = _sample_autonomous_hop_at(noise, new_sp, eid_a, next_hop, t_cur)
                    if isfinite(τ_act)
                        st.ev_seq += 1
                        push!(event_heap, _AutoEvent(t_cur + τ_act, st.ev_seq, eid_a, u_idx, u_next, rx_next, next_hop, ι_a, t_cur, 0.0, t_cur + τ_act, cur_epoch))
                    else
                        push!(still_abs, (eid_a, ι_a, t_ent_a, init_a, hop_a, cur_epoch))
                    end
                else
                    τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, new_sp, eid_a, next_hop, dt, hazard_mode, dwell_rounding, t_cur)
                    if isfinite(τ_d)
                        st.ev_seq += 1
                        push!(event_heap, _AutoEvent(t_cur + τ_d, st.ev_seq, eid_a, u_idx, u_next, rx_next, next_hop, ι_a, t_cur, 0.0, t_cur + τ_raw, cur_epoch))
                    else
                        push!(still_abs, (eid_a, ι_a, t_ent_a, init_a, hop_a, cur_epoch))
                    end
                end
            elseif carry_autonomous
                # Occupant drew chronic τ == Inf from active `old_sp`, and `new_sp != old_sp` under `carry_autonomous = true`.
                # Preserve unchanged chronic clocks/branches while racing newly enabled / cured clocks & branches!
                t_birth = t_ent_a - init_a
                best_τ = Inf
                best_dest = 0
                best_rx = 0
                best_was_cured = false

                # 1. Handle cured chronic @branch arm in :branching or :composite
                if (new_sp.policy === :branching || new_sp.policy === :composite) &&
                   (old_sp.policy === :branching || old_sp.policy === :composite)
                    # Collect old branches that could produce τ == Inf (weight proportional to p_old * P(D_old == Inf))
                    inf_b_w = Float64[]
                    inf_b_new_idx = Int[]
                    for (kb, rx_b) in enumerate(old_sp.branch_rx_idxs)
                        p_inf_old = _prob_at_inf(old_sp.branch_dists[kb])
                        p_inf_old > 0.0 || continue
                        w_b = old_sp.branch_probs[kb] * p_inf_old
                        w_b > 0.0 || continue
                        # Match corresponding branch in new_sp by rx_idx
                        nb_pos = findfirst(==(rx_b), new_sp.branch_rx_idxs)
                        push!(inf_b_w, w_b)
                        push!(inf_b_new_idx, nb_pos === nothing ? 0 : nb_pos)
                    end
                    if !isempty(inf_b_w)
                        picked_i = length(inf_b_w) == 1 ? 1 : _draw_cat_carry(noise, inf_b_w, eid_a, iv_seq, 50)
                        nb_pos = inf_b_new_idx[picked_i]
                        if nb_pos > 0
                            d_new_b = new_sp.branch_dists[nb_pos]
                            # Check if this chronic branch was cured (now has finite mass / smaller P(Inf))
                            d_old_b = old_sp.branch_dists[findfirst(==(new_sp.branch_rx_idxs[nb_pos]), old_sp.branch_rx_idxs)]
                            if d_new_b != d_old_b && _dist_has_finite_mass_strict(d_new_b) &&
                               (_prob_at_inf(d_new_b) < _prob_at_inf(d_old_b))
                                a_cur = max(0.0, t_cur - t_birth)
                                τ_b = _carry_cured_chronic_dwell(d_old_b, d_new_b, a_cur, noise, eid_a, 51, iv_seq)
                                if τ_b < best_τ
                                    best_τ = τ_b
                                    best_dest = _dest_to_int(new_sp.branch_dest_idxs[nb_pos])
                                    best_rx = new_sp.branch_rx_idxs[nb_pos]
                                    best_was_cured = true
                                end
                            end
                        end
                    end
                elseif (new_sp.policy === :branching || new_sp.policy === :composite) &&
                       !(old_sp.policy === :branching || old_sp.policy === :composite)
                    # Switched from non-branching chronic exit into a branching spec
                    if any(d -> _dist_has_finite_mass_strict(d), new_sp.branch_dists)
                        kb_new = draw_categorical(noise, new_sp.branch_probs, eid_a, 52, iv_seq)
                        τ_b = draw_from_dist(noise, LANE_CARRY, new_sp.branch_dists[kb_new], eid_a, 53, iv_seq)
                        if τ_b < best_τ
                            best_τ = τ_b
                            best_dest = _dest_to_int(new_sp.branch_dest_idxs[kb_new])
                            best_rx = new_sp.branch_rx_idxs[kb_new]
                        end
                    end
                end

                # 2. Race newly enabled or cured independent competing / external exits
                cand_rxs = new_sp.policy === :composite ? new_sp.ext_rx_idxs :
                           (new_sp.policy === :competing || new_sp.policy === :markov ? new_sp.rx_idxs : Int[])
                cand_dests = new_sp.policy === :composite ? new_sp.ext_dest_idxs : new_sp.dest_idxs
                cand_dists = new_sp.policy === :composite ? new_sp.ext_dists : new_sp.dists
                cand_td = new_sp.policy === :composite ? new_sp.ext_time_dep : new_sp.dist_time_dep
                cand_fns = new_sp.policy === :composite ? new_sp.ext_dist_fns : new_sp.dist_fns
                for (kn, rx_k) in enumerate(cand_rxs)
                    d_old_k = _find_rx_dist_at(old_sp, rx_k, t_birth)
                    is_td_k = (new_sp.has_time_dep && kn <= length(cand_td) && cand_td[kn])
                    # For time-dependent `~ Dist(t)`, compare at the occupant's entry time `t_birth` first:
                    # an unrelated parameter change (e.g. β) leaves `d_new_birth == d_old_k` and must NOT redraw!
                    if is_td_k && d_old_k !== nothing
                        d_new_birth = try _eval_dist_at(cand_fns[kn], new_sp.p_sym, t_birth, true) catch; nothing end
                        if d_new_birth !== nothing && d_new_birth == d_old_k
                            continue
                        end
                    end
                    d_new_k = is_td_k ? _eval_dist_at(cand_fns[kn], new_sp.p_sym, t_cur, true) : cand_dists[kn]
                    is_cured_mixed = (d_old_k !== nothing && d_new_k != d_old_k &&
                                      _prob_at_inf(d_old_k) > 0.0 && _prob_at_inf(d_new_k) < _prob_at_inf(d_old_k))
                    if d_old_k === nothing || !_dist_has_finite_mass_strict(d_old_k) || is_cured_mixed
                        τ_cand = if is_cured_mixed
                            a_cur = max(0.0, t_cur - t_birth)
                            _carry_cured_chronic_dwell(d_old_k, d_new_k, a_cur, noise, eid_a, 100 + kn, iv_seq)
                        elseif dt !== nothing && hazard_mode === :probability && new_sp.policy === :markov
                            pk = new_sp.rates[kn]
                            (0.0 <= pk <= 1.0) || throw(DomainError(pk, "SellkeDiscrete(hazard_mode=:probability): exit probability must lie in [0, 1]; got $pk."))
                            if pk <= 0.0
                                Inf
                            elseif pk == 1.0
                                dt
                            else
                                e_r = draw_exp(noise, LANE_CARRY, eid_a, 100 + kn, iv_seq)
                                λ_r = -log1p(-pk)
                                q_r = e_r / λ_r
                                isfinite(q_r) ? (q_r * dt) : (isfinite(e_r) ? exp(log(e_r) - log(λ_r) + log(dt)) : Inf)
                            end
                        else
                            draw_from_dist(noise, LANE_CARRY, d_new_k, eid_a, 100 + kn, iv_seq)
                        end
                        if τ_cand < best_τ
                            best_τ = τ_cand
                            best_dest = _dest_to_int(cand_dests[kn])
                            best_rx = rx_k
                            best_was_cured = is_cured_mixed
                        end
                    end
                end
                if isfinite(best_τ)
                    st.ev_seq += 1
                    t_sched = if dt === nothing
                        t_cur + best_τ
                    else
                        eff_r = new_sp.policy === :markov ? :ceil : dwell_rounding
                        t_cur + (best_τ == 0.0 ? (new_sp.policy === :markov ? dt : 0.0) : _quantize_dwell_to_grid(best_τ, dt, eff_r))
                    end
                    ent_new = best_was_cured ? t_ent_a : t_cur
                    init_new = best_was_cured ? init_a : 0.0
                    push!(event_heap, _AutoEvent(t_sched, st.ev_seq, eid_a, u_idx, best_dest, best_rx, hop_a + 1, ι_a, ent_new, init_new, t_cur + best_τ, cur_epoch))
                else
                    push!(still_abs, (eid_a, ι_a, t_ent_a, init_a, hop_a, cur_epoch))
                end
            else
                push!(still_abs, (eid_a, ι_a, t_ent_a, init_a, hop_a, occ_ep))
            end
        end
        absorbing_occ[u_idx] = still_abs
    end
    return nothing
end

function _compile_het_base_for_rx_list(adapted::AdaptedSystem, sc::StructuralClassification,
                                       driven_rx_list::Vector{Int},
                                       param_values::Dict{Any, Float64},
                                       inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
                                       kernel_vec)
    n_sp = length(adapted.species)
    n_drx = length(driven_rx_list)
    het_rx_mode = zeros(Int, n_drx)
    weighted_donor = BitVector(inf_dists[i] !== nothing || _has_kernel(kernel_vec, i) for i in 1:n_sp)
    if !any(weighted_donor) || n_drx == 0
        h_exprs = Any[sc.per_capita_hazards[r] for r in driven_rx_list]
        return (_compile_hazard_functions(adapted, h_exprs, param_values; cache_key = driven_rx_list), het_rx_mode)
    end
    het_base_exprs = Vector{Any}(undef, n_drx)
    dual_idxs = Int[]
    dual_exprs = Any[]
    need_base = false
    Base.@lock _SYMBOLICS_LOCK begin
        eff_syms = [Symbolics.variable(Symbol(:__sellke_eff_, i)) for i in 1:n_sp]
        eff_sub_map = Dict{Any, Any}(adapted.species[i] => eff_syms[i] for i in 1:n_sp if weighted_donor[i])
        for (k, r_idx) in enumerate(driven_rx_list)
            if !_is_driven_rx_infection(sc, adapted, r_idx)
                het_rx_mode[k] = 0
                het_base_exprs[k] = sc.per_capita_hazards[r_idx]
                continue
            end
            rx = adapted.reactions[r_idx]
            src_sp = sc.reaction_sources[r_idx]
            het_subs = Int[]
            if !rx.only_use_rate
                for (si, st) in rx.substrates
                    if si != src_sp && st == 1 && weighted_donor[si]
                        push!(het_subs, si)
                    end
                end
            end
            has_weighted_in_rate = let rv = Symbolics.get_variables(rx.rate_expr)
                any(si -> weighted_donor[si] && any(v -> isequal(v, adapted.species[si]), rv), 1:n_sp)
            end
            if length(het_subs) == 1 && !has_weighted_in_rate
                c_sp = het_subs[1]
                het_rx_mode[k] = c_sp
                base_ex = rx.rate_expr
                for (si, st) in rx.substrates
                    if si == c_sp
                        continue
                    elseif si == src_sp
                        if st > 1
                            sp_sym = adapted.species[si]
                            for m in 1:(st - 1)
                                base_ex = base_ex * (sp_sym - m)
                            end
                            if adapted.combinatoric_ratelaws
                                base_ex = base_ex / factorial(st)
                            end
                        end
                        continue
                    end
                    sp_sym = adapted.species[si]
                    for m in 0:(st - 1)
                        base_ex = base_ex * (m == 0 ? sp_sym : (sp_sym - m))
                    end
                    if adapted.combinatoric_ratelaws && st > 1
                        base_ex = base_ex / factorial(st)
                    end
                end
                het_base_exprs[k] = base_ex
                need_base = true
            else
                h_ex = sc.per_capita_hazards[r_idx]
                h_vars = Symbolics.get_variables(h_ex)
                w_in_h = [si for si in 1:n_sp if weighted_donor[si] && any(v -> isequal(v, adapted.species[si]), h_vars)]
                if length(w_in_h) == 1
                    c_sp = w_in_h[1]
                    ok_lin, coeff_ex = _extract_donor_factor(h_ex, adapted.species[c_sp])
                    if ok_lin
                        het_rx_mode[k] = c_sp
                        het_base_exprs[k] = coeff_ex
                        need_base = true
                    else
                        het_rx_mode[k] = -2
                        het_base_exprs[k] = 0
                        push!(dual_idxs, k)
                        push!(dual_exprs, _rewrite_het_numerator_only(h_ex, eff_sub_map))
                    end
                elseif !isempty(w_in_h)
                    het_rx_mode[k] = -2
                    het_base_exprs[k] = 0
                    push!(dual_idxs, k)
                    push!(dual_exprs, _rewrite_het_numerator_only(h_ex, eff_sub_map))
                else
                    het_rx_mode[k] = 0
                    het_base_exprs[k] = h_ex
                end
            end
        end
        base_compiled = need_base ? _compile_hazard_functions(adapted, het_base_exprs, param_values) :
                        _compile_hazard_functions(adapted, Any[sc.per_capita_hazards[r] for r in driven_rx_list], param_values; cache_key = driven_rx_list)
        if !isempty(dual_idxs)
            p_vec = Float64[param_values[p] for p in adapted.parameters]
            dual_fn!, has_p_d = if isempty(adapted.parameters)
                _, fn! = Symbolics.build_function(dual_exprs, adapted.species, eff_syms, adapted.iv; expression = Val(false))
                (fn!, false)
            else
                _, fn! = Symbolics.build_function(dual_exprs, adapted.species, eff_syms, adapted.parameters, adapted.iv; expression = Val(false))
                (fn!, true)
            end
            return (_CompiledHazards(_DualHetBaseEval(base_compiled.eval!, dual_fn!, dual_idxs, p_vec, has_p_d)), het_rx_mode)
        end
        return (base_compiled, het_rx_mode)
    end
end

function _get_cached_iv_epoch_report(base_report::CompilationReport,
                                     pvals::Dict{Any, Float64},
                                     keep_params::Set{Symbol})::CompilationReport
    adapted = base_report.structural.adapted
    key_tuple = (
        :__iv_epoch__,
        Tuple(pvals[p] for p in adapted.parameters),
        Tuple(sort!(collect(keep_params))),
    )
    c = base_report.cache
    Base.@lock c.lock begin
        cached = get(c.iv_epoch_reports, key_tuple, nothing)
        cached !== nothing && return cached::CompilationReport
    end
    Base.@lock _SYMBOLICS_LOCK begin
        Base.@lock c.lock begin
            cached = get(c.iv_epoch_reports, key_tuple, nothing)
            cached !== nothing && return cached::CompilationReport
        end
        rep = classify_params(base_report.structural, pvals;
                              equivalence = base_report.equivalence,
                              allow_shed_species = base_report.allow_shed_species,
                              keep_params = keep_params)
        Base.@lock c.lock begin
            if length(c.iv_epoch_reports) >= 256
                # Evict one entry rather than wiping the entire cache on cyclic workloads
                delete!(c.iv_epoch_reports, first(keys(c.iv_epoch_reports)))
            end
            c.iv_epoch_reports[key_tuple] = rep
        end
        return rep
    end
end

function _simulate_hybrid(report::CompilationReport,
                          u0::Vector{Int},
                          tspan::Tuple{Float64, Float64},
                          alg::SellkeHybrid;
                          noise::AbstractSellkeNoise,
                          saveat = nothing,
                          save_events::Bool = false,
                          maxevents::Int = 10_000_000,
                          initial_condition = :fresh,
                          exit_grouping::Symbol = :role)
    inv_alg = alg.inversion
    cflow = alg.continuous_flow

    sc = report.structural
    adapted = sc.adapted
    validate_initial_history(initial_condition, adapted, u0)

    # Strict contract & structural guards (ADR-007)
    is_aggregate_inverter = (inv_alg isa CHVInversion) || (inv_alg isa ThinningInversion)
    if is_aggregate_inverter && report.equivalence === :coupled
        throw(ArgumentError("$(nameof(typeof(inv_alg))) is a count-law backend and does not satisfy `equivalence = :coupled` (ADR-007). Use `CalendarTimeInversion()` or `AnalyticInversion()` for coupled replay."))
    end
    if inv_alg isa QuadratureInversion && cflow !== nothing
        throw(ArgumentError("QuadratureInversion is restricted strictly to `xc`-free hazards (ADR-007); cannot be combined with a `ContinuousFlow`. Use `CalendarTimeInversion()` or `CHVInversion()`."))
    end
    if inv_alg isa AnalyticInversion && cflow !== nothing
        throw(ArgumentError("AnalyticInversion does not integrate a `ContinuousFlow`; use `CalendarTimeInversion()`, `CHVInversion()`, or `ThinningInversion()`."))
    end
    if inv_alg isa AnalyticInversion && any(iv -> !isempty(iv.updates), alg.interventions)
        throw(ArgumentError("AnalyticInversion uses a fixed closed-form cumulative hazard closure and does not support parameter-updating `ScheduledIntervention`s; use `CalendarTimeInversion()`, `QuadratureInversion()`, `CHVInversion()`, or `ThinningInversion()`."))
    end
    if report.level === :rtc || report.level === :unsupported
        throw(ArgumentError("SellkeHybrid requires a `:final_size` or `:trajectory` model; got `:$(report.level)`."))
    end

    t0, t_end = tspan
    (isfinite(t0) && isfinite(t_end) && t_end >= t0) ||
        throw(ArgumentError("SellkeHybrid requires finite tspan `(t0, t_end)` with `t_end >= t0` (mandatory horizon cutoff per ADR-007)."))

    n_sp = length(adapted.species)
    length(u0) == n_sp || throw(ArgumentError("u0 length mismatch."))
    all(>=(0), u0) || throw(ArgumentError("Initial species counts must be non-negative integers."))

    # Partition interventions: apply parameter updates strictly BEFORE t0 (iv.time < t0) before initial compilation;
    # keep iv.time == t0 in `ivs` so it fires immediately AFTER founders are sampled (respecting `carry_autonomous = false`
    # and applying t == t0 StatePulses cleanly after InitialHistory / :equilibrium!).
    ivs_init = isempty(alg.interventions) ? ScheduledIntervention[] :
               ScheduledIntervention[iv for iv in alg.interventions if iv.time < t0]
    ivs = isempty(alg.interventions) ? ScheduledIntervention[] :
          ScheduledIntervention[iv for iv in alg.interventions if t0 <= iv.time <= t_end]
    n_ivs_applied = length(ivs_init)

    # Protect all intervention-targeted parameters from zero-rate pruning so 0 -> positive works!
    iv_touched_params = Set{Symbol}()
    for iv in alg.interventions
        for (psym, _) in iv.updates
            push!(iv_touched_params, psym)
        end
    end

    active_report = report
    cur_pvals = nothing
    if !isempty(ivs_init) && any(iv -> !isempty(iv.updates), ivs_init)
        cur_pvals = copy(report.param_values)
        for iv in ivs_init
            for (psym, pval) in iv.updates
                p_idx = findfirst(==(psym), adapted.parameter_names)
                p_idx === nothing && throw(ArgumentError("ScheduledIntervention parameter `:$psym` not found in system."))
                cur_pvals[adapted.parameters[p_idx]] = pval
            end
        end
        active_report = _get_cached_iv_epoch_report(report, cur_pvals, iv_touched_params)
    elseif !isempty(iv_touched_params)
        active_report = _get_cached_iv_epoch_report(report, report.param_values, iv_touched_params)
    end
    if active_report.level === :rtc || active_report.level === :unsupported
        throw(ArgumentError("SellkeHybrid requires a `:final_size` or `:trajectory` model after applying intervention-touched parameters; got `:$(active_report.level)`."))
    end

    # Auto-compile declarative @flow if cflow wasn't supplied explicitly on alg
    flow_p_vec = nothing
    if cflow === nothing && adapted.system_metadata !== nothing && adapted.system_metadata.flow_spec !== nothing
        cflow, flow_p_vec = _compile_flow_spec(active_report, exit_grouping)
    end
    if inv_alg isa QuadratureInversion && cflow !== nothing
        throw(ArgumentError("QuadratureInversion is restricted strictly to `xc`-free hazards (ADR-007); cannot be combined with a `ContinuousFlow` or `@flow`. Use `CalendarTimeInversion()` or `CHVInversion()`."))
    end
    if inv_alg isa AnalyticInversion && cflow !== nothing
        throw(ArgumentError("AnalyticInversion does not integrate a `ContinuousFlow` or `@flow`; use `CalendarTimeInversion()`, `CHVInversion()`, or `ThinningInversion()`."))
    end

    auto_exits_vec = _get_cached_auto_exits_vec(active_report)
    sus_dists, inf_dists = _get_cached_het_dists(active_report)
    has_het_inf = any(!isnothing, inf_dists)
    kernels = _get_cached_infectivity_kernels(active_report)
    kernel_vec = _kernels_to_vec(kernels, n_sp)
    if inv_alg isa AnalyticInversion && (has_het_inf || kernel_vec !== nothing)
        throw(ArgumentError("AnalyticInversion passes aggregate counts `u` and does not support individual `[infectivity]` heterogeneity or `@infectivity` kernels; use `CalendarTimeInversion()`, `QuadratureInversion()`, `CHVInversion()`, or `ThinningInversion()`."))
    end
    plan = _get_cached_driven_plan(active_report, exit_grouping)

    active_driven = plan.active_driven
    groups = plan.groups
    groups_by_class = plan.groups_by_class
    driven_rx_list = plan.driven_rx_list
    entry_rxs = plan.entry_rxs
    thresh_gids = Int[g for g in eachindex(groups) if groups[g].threshold_dist !== nothing]
    has_thresh = !isempty(thresh_gids)
    has_time_dep = !adapted.is_autonomous || any(rx -> rx.time_dependent, adapted.reactions)

    if has_thresh && inv_alg isa ThinningInversion
        throw(ArgumentError("Generalized `[threshold = ...]` driven reactions are supported by `CalendarTimeInversion()` and `CHVInversion()`, not `ThinningInversion()`."))
    end

    if !isempty(entry_rxs) && (inv_alg isa AnalyticInversion || inv_alg isa QuadratureInversion)
        throw(ArgumentError("$(nameof(typeof(inv_alg))) does not support spontaneous entry channels (`∅ --> X`); use `CalendarTimeInversion()`, `CHVInversion()`, or `ThinningInversion()`."))
    end
    if is_aggregate_inverter
        for d_sp in active_driven
            if sus_dists[d_sp] !== nothing
                throw(ArgumentError("$(nameof(typeof(inv_alg))) requires homogeneous susceptibility on driven compartment `$(adapted.species_names[d_sp])`; use `CalendarTimeInversion()`, `AnalyticInversion()`, or `QuadratureInversion()` for `[susceptibility = ...]` heterogeneity."))
            end
        end
    end

    driven_h_eval = plan.driven_h_eval
    driven_het_base_eval = plan.driven_het_base_eval
    het_rx_mode = copy(plan.het_rx_mode)
    entry_eval = plan.entry_eval
    h_buf = Vector{Float64}(undef, length(driven_rx_list))
    h_alt_buf = (has_het_inf || kernel_vec !== nothing) ? Vector{Float64}(undef, length(driven_rx_list)) : Float64[]

    # Continuous state xc (empty vector if xc-free)
    n_xc = cflow === nothing ? 0 : length(cflow.u0)
    xc = cflow === nothing ? Float64[] : copy(cflow.u0)
    xc_ts = Float64[t0]
    xc_vals = Vector{Float64}[copy(xc)]

    # Discrete state u, raw counts u_counts, effective infectivity u_eff, and severity
    u = copy(u0)
    u_counts = Vector{Float64}(undef, n_sp)
    u_eff = Vector{Float64}(undef, n_sp)
    u_eff_exp = zeros(Int, n_sp)
    raw_sev = zeros(Float64, n_sp)
    @inbounds for i in 1:n_sp
        fv = Float64(u0[i])
        u_counts[i] = fv
        u_eff[i] = fv
    end
    if has_het_inf || kernel_vec !== nothing
        for u_idx in 1:n_sp
            if inf_dists[u_idx] !== nothing || _has_kernel(kernel_vec, u_idx)
                u_eff[u_idx] = 0.0
            end
        end
    end
    active_inf_pool = kernel_vec === nothing ? nothing : _ActiveInfectivePool()

    nD = length(active_driven)
    nG = length(groups)
    nE = length(entry_rxs)

    Λ = zeros(Float64, nG)
    entry_residuals = isempty(entry_rxs) ? Float64[] :
        Float64[draw_exp(noise, LANE_CHANNEL, entry_rxs[k], 0, 1) for k in 1:nE]
    entry_fire_idx = isempty(entry_rxs) ? Int[] : ones(Int, nE)

    transfer_srcs = _collect_transfer_source_species(ivs, adapted)
    track_absorbing = falses(n_sp)
    for r in eachindex(adapted.reactions)
        s_r = sc.reaction_sources[r]
        if s_r !== nothing
            track_absorbing[s_r] = true
        end
    end
    for ts_idx in transfer_srcs
        track_absorbing[ts_idx] = true
    end
    fpa_hybrid = alg.force_per_agent ? union(transfer_srcs, Set(active_driven)) : copy(transfer_srcs)
    driven_inf_weights = [Dict{UInt64, Float64}() for _ in 1:n_sp]
    has_driven_inf_or_k = false
    for d_sp in active_driven
        if (has_het_inf && inf_dists[d_sp] !== nothing) || _has_kernel(kernel_vec, d_sp)
            push!(fpa_hybrid, d_sp)
            has_driven_inf_or_k = true
        end
    end
    use_pools_outer = !is_aggregate_inverter || has_thresh || has_driven_inf_or_k
    pools = if !use_pools_outer
        _DrivenClassPool[]
    else
        _init_driven_pools(active_driven, groups, groups_by_class, u0, sus_dists, noise, report.equivalence;
                           track_active_for_thresh = (is_aggregate_inverter && has_thresh) || has_driven_inf_or_k,
                           force_per_agent_species = fpa_hybrid,
                           struct_driven = sc.driven)
    end
    if has_driven_inf_or_k
        for c_idx in 1:nD
            d_sp = active_driven[c_idx]
            has_k_d = _has_kernel(kernel_vec, d_sp)
            d_inf_d = has_het_inf ? inf_dists[d_sp] : nothing
            (d_inf_d !== nothing || has_k_d) || continue
            nc_p = pools[c_idx].class_idx
            for ag in 1:u0[d_sp]
                eid_ag = pack_entity_id(nc_p, ag)
                ι_ag = d_inf_d === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf_d, eid_ag, d_sp, 1)
                driven_inf_weights[d_sp][eid_ag] = ι_ag
                if d_inf_d !== nothing && !has_k_d
                    _add_u_eff_scaled!(u_eff, u_eff_exp, d_sp, ι_ag)
                end
                if has_k_d
                    a_init_d = _sample_inactive_initial_age(noise, initial_condition, adapted.species_names[d_sp], ag, eid_ag)
                    _add_active_infective!(active_inf_pool, eid_ag, d_sp, t0, a_init_d, ι_ag)
                end
            end
        end
    end

    # Initialize autonomous founders (preserving sampled initial age for @infectivity kernels!)
    struct_driven_set = Set(sc.driven)
    event_heap = BinaryMinHeap{_AutoEvent}()
    absorbing_occ = [Tuple{UInt64, Float64, Float64, Float64, Int, Int}[] for _ in 1:n_sp]
    ev_seq = 0
    founder_seq = 0
    auto_init_order = plan.active_auto
    for u_idx in auto_init_order
        spec = auto_exits_vec[u_idx]
        has_k = _has_kernel(kernel_vec, u_idx)
        if _should_skip_pruned_driven_founder(u_idx, struct_driven_set, spec, (has_het_inf && inf_dists[u_idx] !== nothing) || has_k)
            if track_absorbing[u_idx] && !isempty(ivs)
                s_cls_p = something(findfirst(==(u_idx), sc.driven), 1)
                for occ_idx in 1:u0[u_idx]
                    push!(absorbing_occ[u_idx], (pack_entity_id(s_cls_p, occ_idx), 1.0, t0, 0.0, 1, 1))
                end
            end
            continue
        end
        d_inf_u = has_het_inf ? inf_dists[u_idx] : nothing
        if _is_auto_spec_inactive(spec) && d_inf_u === nothing && !has_k && !track_absorbing[u_idx]
            founder_seq += u0[u_idx]
            continue
        end
        for occ_idx in 1:u0[u_idx]
            founder_seq += 1
            eid = pack_entity_id(0, founder_seq)
            d_inf = has_het_inf ? inf_dists[u_idx] : nothing
            ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, u_idx, 1)
            if d_inf !== nothing && !has_k
                _add_u_eff_scaled!(u_eff, u_eff_exp, u_idx, ι)
            end
            sampled_age = 0.0
            if !_is_auto_spec_inactive(spec)
                τ, u_next, rx_idx, sampled_age = _sample_initial_autonomous_hop_with_age(
                    noise, spec, initial_condition, adapted.species_names[u_idx], occ_idx, eid, t0
                )
                if isfinite(τ)
                    ev_seq += 1
                    push!(event_heap, _AutoEvent(t0 + τ, ev_seq, eid, u_idx, _dest_to_int(u_next), rx_idx, 1, ι, t0, sampled_age))
                elseif track_absorbing[u_idx]
                    push!(absorbing_occ[u_idx], (eid, ι, t0, sampled_age, 1, 1))
                end
            else
                sampled_age = _sample_inactive_initial_age(noise, initial_condition, adapted.species_names[u_idx], occ_idx, eid)
                if track_absorbing[u_idx]
                    push!(absorbing_occ[u_idx], (eid, ι, t0, sampled_age, 1, 1))
                end
            end
            if has_k
                _add_active_infective!(active_inf_pool, eid, u_idx, t0, sampled_age, ι)
            end
        end
    end

    chv_budget = inv_alg isa CHVInversion ? draw_exp(noise, LANE_CHANNEL, 900_001, 0, 1) : 0.0
    st = _HybridLoopCounters(t0, ev_seq, 1, 1, 0, 0, 0, 0,
                             chv_budget, 1, SciMLBase.ReturnCode.Success, 1,
                             false, 0.0, Inf, 0.0, 0, false, 0.0, 0)
    epoch_specs = Vector{Vector{Union{Nothing, CompiledAutonomousExit}}}([auto_exits_vec])
    epoch_times = Float64[t0]
    time_bps = _extract_time_breakpoints(adapted, active_report.param_values, t0, t_end)

    # Prepare saveat schedule
    save_grid = _build_save_grid(saveat, t0, t_end)
    save_cursor = 1

    ts = Float64[]
    us = Vector{Vector{Int}}()
    if save_grid === nothing
        push!(ts, t0)
        push!(us, copy(u))
    end
    st.save_cursor = save_cursor

    ev_times = save_events ? Float64[] : nothing
    ev_rxs   = save_events ? Int[]     : nothing
    ev_eids  = save_events ? UInt64[]  : nothing
    ev_enters = save_events ? Float64[] : nothing
    ev_init_ages = save_events ? Float64[] : nothing

    agg_rank = is_aggregate_inverter ? ones(Int, nG) : Int[]
    gh_tmp = zeros(Float64, nG)
    er_tmp = zeros(Float64, nE)
    outcome_w = Vector{Float64}(undef, plan.max_outcomes)

    # Preallocate reusable ODE workspace & scratch buffers ONCE per solve!
    ws_ode, y0_buf, rem_Q, rem_E, dxc_buf = if inv_alg isa CalendarTimeInversion
        n_aug = n_xc + nG + nE
        (_DOPRI5Workspace(n_aug), Vector{Float64}(undef, n_aug),
         Vector{Float64}(undef, nG), Vector{Float64}(undef, nE),
         Vector{Float64}(undef, n_xc))
    elseif inv_alg isa CHVInversion
        n_chv = 1 + n_xc + nG
        (_DOPRI5Workspace(n_chv), Vector{Float64}(undef, n_chv),
         has_thresh ? Vector{Float64}(undef, nG) : Float64[], Float64[],
         Vector{Float64}(undef, n_xc))
    elseif inv_alg isa ThinningInversion && n_xc > 0
        (_DOPRI5Workspace(n_xc), Float64[], Float64[], Float64[], Float64[])
    else
        (nothing, Float64[], Float64[], Float64[], Float64[])
    end

    driven_h_exprs = nothing
    entry_p_exprs = nothing
    entry_key = isempty(entry_rxs) ? nothing : Int[-r for r in entry_rxs]
    Λ_val = zeros(Float64, nG)
    Λ_exp = zeros(Int, nG)
    total_Λ = zeros(Float64, nG)

    while true
        paused_iv = _hybrid_inner_loop!(
            inv_alg, cflow, driven_h_eval, driven_het_base_eval, entry_eval, kernel_vec, active_inf_pool,
            adapted, sc, plan, auto_exits_vec, inf_dists, has_het_inf, has_time_dep,
            pools, event_heap, absorbing_occ, track_absorbing, noise, u, u_counts, u_eff, raw_sev, xc, xc_ts, xc_vals,
            Λ, entry_residuals, entry_fire_idx, agg_rank,
            gh_tmp, er_tmp, h_buf, h_alt_buf, outcome_w,
            ws_ode, y0_buf, rem_Q, rem_E, thresh_gids, dxc_buf,
            ts, us, save_grid, save_events, ev_times, ev_rxs,
            ev_eids, ev_enters, ev_init_ages,
            ivs, t_end, maxevents, st, het_rx_mode, driven_inf_weights, time_bps, u_eff_exp,
            Λ_val, Λ_exp, total_Λ
        )
        paused_iv || break

        # Drain ALL ScheduledInterventions whose scheduled time has been reached at st.t
        while st.iv_cursor <= length(ivs) && ivs[st.iv_cursor].time <= st.t
            iv = ivs[st.iv_cursor]
            st.iv_cursor += 1
            n_ivs_applied += 1
            st.thin_active = false
            st.chv_pr_active = false
            if !isempty(iv.updates)
                if cur_pvals === nothing
                    cur_pvals = copy(active_report.param_values)
                end
                if driven_h_exprs === nothing
                    driven_h_exprs = Any[sc.per_capita_hazards[r] for r in driven_rx_list]
                    entry_p_exprs = Any[adapted.reactions[r].propensity_expr for r in entry_rxs]
                end
                for (psym, pval) in iv.updates
                    p_idx = findfirst(==(psym), adapted.parameter_names)
                    p_idx === nothing && throw(ArgumentError("ScheduledIntervention parameter `:$psym` not found in system."))
                    cur_pvals[adapted.parameters[p_idx]] = pval
                    if flow_p_vec !== nothing
                        flow_p_vec[p_idx] = pval
                    end
                end
                # Cache-backed runtime-parameter RGF rebind (zero LLVM recompilation!)
                driven_h_eval = _compile_hazard_functions(adapted, driven_h_exprs, cur_pvals; cache_key = driven_rx_list)
                entry_eval = _compile_hazard_functions(adapted, entry_p_exprs, cur_pvals; cache_key = entry_key)
                # Cached epoch classification with keep_params (zero lock contention on repeated ensembles!)
                iv_rep = _get_cached_iv_epoch_report(report, cur_pvals, iv_touched_params)
                auto_exits_vec = _get_cached_auto_exits_vec(iv_rep)
                push!(epoch_specs, auto_exits_vec)
                push!(epoch_times, st.t)
                st.cur_epoch = length(epoch_specs)
                time_bps = _extract_time_breakpoints(adapted, cur_pvals, t0, t_end)
                sus_dists, inf_dists = _get_cached_het_dists(iv_rep)
                has_het_inf = any(!isnothing, inf_dists)
                # Update driven pool susceptibility & threshold distributions for subsequent re-entrants/births
                if !isempty(pools)
                    iv_thresh_map = _compile_driven_thresholds(iv_rep)
                    for (c_idx, pc) in enumerate(pools)
                        pc.sus_dist = sus_dists[pc.src_sp]
                        if !isempty(iv_thresh_map)
                            for (gl, gid) in enumerate(groups_by_class[c_idx])
                                grp = groups[gid]
                                if length(grp.rx_idxs) == 1 && haskey(iv_thresh_map, grp.rx_idxs[1])
                                    pc.group_thresh_dists[gl] = iv_thresh_map[grp.rx_idxs[1]]
                                end
                            end
                        end
                    end
                end
                if iv.carry_autonomous && !isempty(event_heap)
                    event_heap, dropped_occ = _carry_event_heap(event_heap, epoch_specs, st.cur_epoch, st.t, noise, n_ivs_applied; epoch_times = epoch_times)
                    for (src_u, eid_d, ι_d, t_ent_d, init_a_d, hop_d, occ_ep_d) in dropped_occ
                        if track_absorbing[src_u]
                            push!(absorbing_occ[src_u], (eid_d, ι_d, t_ent_d, init_a_d, hop_d, occ_ep_d))
                        end
                    end
                end
                # Activate inactive-origin occupants or race newly enabled competing exits under carry_autonomous
                _reactivate_or_carry_absorbing_occ!(
                    absorbing_occ, event_heap, epoch_specs, plan.active_auto,
                    st.cur_epoch, st.t, iv.carry_autonomous, noise, n_ivs_applied, st
                )
                k_new = _get_cached_infectivity_kernels(iv_rep)
                kernel_vec = _kernels_to_vec(k_new, n_sp)
                if kernel_vec !== nothing && active_inf_pool === nothing
                    active_inf_pool = _ActiveInfectivePool()
                end
                if has_het_inf || kernel_vec !== nothing
                    iv_plan = _get_cached_driven_plan(iv_rep, exit_grouping)
                    if iv_plan.driven_rx_list == driven_rx_list
                        driven_het_base_eval = iv_plan.driven_het_base_eval
                        copyto!(het_rx_mode, iv_plan.het_rx_mode)
                    else
                        driven_het_base_eval, new_hrm = _compile_het_base_for_rx_list(
                            adapted, sc, driven_rx_list, cur_pvals, inf_dists, kernel_vec
                        )
                        copyto!(het_rx_mode, new_hrm)
                    end
                    if length(h_alt_buf) < length(driven_rx_list)
                        resize!(h_alt_buf, length(driven_rx_list))
                    end
                else
                    driven_het_base_eval = driven_h_eval
                    fill!(het_rx_mode, 0)
                end
            end
            if !isempty(iv.state_pulses)
                pulse_changed, event_heap = _apply_hybrid_state_pulses!(
                    iv.state_pulses, st.t, adapted, plan, auto_exits_vec,
                    inf_dists, has_het_inf, kernel_vec, active_inf_pool,
                    pools, use_pools_outer, Λ, event_heap, absorbing_occ, track_absorbing,
                    u, u_counts, u_eff, noise, st, driven_inf_weights, u_eff_exp, Λ_val, Λ_exp, total_Λ
                )
                if pulse_changed && save_grid === nothing
                    if length(ts) == 1 && ts[1] == st.t && st.n_events == 0
                        us[1] = copy(u)
                    else
                        push!(ts, st.t)
                        push!(us, copy(u))
                    end
                end
            end
        end
    end

    # Ensure final saveat points flushed ONLY on Success; on MaxIters/Failure record last valid (st.t, u)
    if save_grid !== nothing
        if st.retcode === SciMLBase.ReturnCode.Success
            while st.save_cursor <= length(save_grid)
                push!(ts, save_grid[st.save_cursor])
                push!(us, copy(u))
                st.save_cursor += 1
            end
        elseif isempty(ts) || ts[end] < st.t
            push!(ts, st.t)
            push!(us, copy(u))
        end
    elseif ts[end] < t_end && st.retcode === SciMLBase.ReturnCode.Success
        push!(ts, t_end)
        push!(us, copy(u))
    end

    inv_name = inv_alg isa CalendarTimeInversion ? :calendar_time :
               inv_alg isa AnalyticInversion ? :analytic :
               inv_alg isa CHVInversion ? :chv :
               inv_alg isa ThinningInversion ? :thinning :
               inv_alg isa QuadratureInversion ? :quadrature : :custom
    atol = hasproperty(inv_alg, :abstol) ? inv_alg.abstol : 0.0
    rtol = hasproperty(inv_alg, :reltol) ? inv_alg.reltol : 0.0
    hmeta = HybridMetadata(inv_name, atol, rtol, st.n_null_jumps, n_ivs_applied, xc_ts, xc_vals)

    sps_names = adapted.species_names
    final_Λ = Dict{Symbol, Float64}()
    for (g_id, grp) in enumerate(groups)
        key = grp.group_local == 1 ? sps_names[grp.src_sp] :
              Symbol(sps_names[grp.src_sp], :_g, grp.group_local)
        final_Λ[key] = total_Λ[g_id] + Λ[g_id]
    end
    sev_dict = Dict{Symbol, Float64}(sps_names[u_idx] => raw_sev[u_idx] for u_idx in plan.active_auto)
    ledger = if save_events
        cens = Tuple{Int, Float64, Float64}[
            (ev.src_u, ev.enter_time - ev.init_age, ev.init_age) for ev in event_heap.valtree
        ]
        for u_idx in plan.active_auto
            for (_, _, t_ent_a, init_a, _, _) in absorbing_occ[u_idx]
                push!(cens, (u_idx, t_ent_a - init_a, init_a))
            end
        end
        EventLedger(ev_times, ev_rxs, ev_eids, ev_enters, ev_init_ages, cens)
    else
        nothing
    end

    return (t = ts, u = us, retcode = st.retcode, events = ledger, n_events = st.n_events,
            rebase_count = st.rebase_count, min_margin = Inf,
            severity = sev_dict, final_pressure = final_Λ,
            hybrid_metadata = hmeta)
end
