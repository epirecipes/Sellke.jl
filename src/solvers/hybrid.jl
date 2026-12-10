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
    ScheduledIntervention(time::Real, updates)

Scheduled piecewise-constant parameter intervention applying `updates` (e.g.,
`[:β => 0.15]`) at exact calendar time `time`, preempting any pending driven crossing.
"""
struct ScheduledIntervention
    time::Float64
    updates::Vector{Pair{Symbol, Float64}}
end

function ScheduledIntervention(t::Real, updates::AbstractVector{<:Pair})
    tv = Float64(t)
    isfinite(tv) || throw(ArgumentError("ScheduledIntervention time must be finite; got $t."))
    ups = Pair{Symbol, Float64}[Symbol(k) => Float64(v) for (k, v) in updates]
    return ScheduledIntervention(tv, ups)
end

ScheduledIntervention(t::Real, u::Pair) = ScheduledIntervention(t, [u])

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

function ContinuousFlow(u0::AbstractVector{<:Real}, f!::Function;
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
struct ThinningInversion{B} <: AbstractHazardInversion
    upper_bound::B
    window::Float64
    function ThinningInversion(upper_bound; window::Real = Inf)
        w = Float64(window)
        w > 0.0 || throw(ArgumentError("ThinningInversion window must be > 0; got $window."))
        return new{typeof(upper_bound)}(upper_bound, w)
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
end

function SellkeHybrid(inversion::AbstractHazardInversion = CalendarTimeInversion();
                      continuous_flow = nothing,
                      interventions::AbstractVector{ScheduledIntervention} = ScheduledIntervention[])
    ivs = sort(collect(interventions); by = iv -> iv.time)
    return SellkeHybrid(inversion, continuous_flow, ivs)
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
function _sellke_quadrature(f::Function, a::Float64, b::Float64;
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

# Extension hook for OrdinaryDiffEq ODE integration (nil default falls back to built-in DOPRI5)
_default_ode_alg(::Any) = nothing

function _integrate_ode_step(rhs!::Function, y0::Vector{Float64}, t0::Float64, t1::Float64,
                             ode_alg, abstol::Float64, reltol::Float64;
                             stop_cond = nothing)
    return _dopri5_integrate(rhs!, y0, t0, t1, abstol, reltol; stop_cond = stop_cond)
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
    t1 <= t0 && return (t = t0, y = y, hit = false)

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
    h = min(t1 - t0, max(1e-6, 0.05 * (t1 - t0)))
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
        @inbounds for i in 1:n
            e = h * ((71/57600) * k1[i] - (71/16695) * k3[i] + (71/1920) * k4[i] -
                     (17253/339200) * k5[i] + (22/525) * k6[i] - (1/40) * k7[i])
            sc = abstol + reltol * max(abs(y[i]), abs(ynew[i]))
            r = e / sc
            err_norm += r * r
        end
        err_norm = sqrt(err_norm * inv_n)

        if err_norm <= 1.0 || h <= 1e-14 * max(1.0, abs(t))
            # Step accepted — check stopping condition on [t, t + h]
            if FS !== Nothing
                g0 = stop_cond(y, t)
                g1 = stop_cond(ynew, t + h)
                if g0 <= 0.0 && g1 >= 0.0
                    if g0 == 0.0
                        return (t = t, y = y, hit = true)
                    elseif g1 == 0.0
                        copyto!(y, 1, ynew, 1, n)
                        return (t = t + h, y = y, hit = true)
                    end
                    # Initial guess via zero-allocation cubic Hermite bisection on θ ∈ [0, 1]
                    hlo = 0.0
                    hhi = 1.0
                    @inbounds for _ in 1:34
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
                    # so root localization matches the requested abstol/reltol even on large steps h.
                    lo, hi = 0.0, 1.0
                    glo, ghi = g0, g1
                    tol_g = max(abstol, reltol * max(1.0, abs(g1 - g0)))
                    tol_t = max(1e-13, 1e-12 * max(1.0, abs(t)))
                    for _ in 1:30
                        _dopri5_trial_step!(yinterp, k2, k3, k4, k5, k6, k7, ytmp, rhs!, y, k1, t, θ_cur * h)
                        gm = stop_cond(yinterp, t + θ_cur * h)
                        if abs(gm) <= tol_g || (hi - lo) * h <= tol_t
                            copyto!(y, 1, yinterp, 1, n)
                            return (t = t + θ_cur * h, y = y, hit = true)
                        end
                        if gm < 0.0
                            lo, glo = θ_cur, gm
                        else
                            hi, ghi = θ_cur, gm
                        end
                        denom = ghi - glo
                        θ_next = denom != 0.0 ? lo - glo * (hi - lo) / denom : 0.5 * (lo + hi)
                        margin = 0.02 * (hi - lo)
                        if !(lo + margin < θ_next < hi - margin)
                            θ_next = 0.5 * (lo + hi)
                        end
                        θ_cur = θ_next
                    end
                    _dopri5_trial_step!(yinterp, k2, k3, k4, k5, k6, k7, ytmp, rhs!, y, k1, t, θ_cur * h)
                    copyto!(y, 1, yinterp, 1, n)
                    return (t = t + θ_cur * h, y = y, hit = true)
                end
            end

            t += h
            copyto!(y, 1, ynew, 1, n)
            copyto!(k1, 1, k7, 1, n)
            fac = err_norm == 0.0 ? 5.0 : min(5.0, max(0.2, 0.9 * err_norm^(-0.2)))
            h *= fac
        else
            fac = max(0.1, 0.9 * err_norm^(-0.25))
            h *= fac
        end
    end

    return (t = t, y = y, hit = false)
end

function _dopri5_integrate(rhs!::Function, y0::Vector{Float64}, t0::Float64, t1::Float64,
                           abstol::Float64, reltol::Float64;
                           stop_cond = nothing)
    ws = _DOPRI5Workspace(length(y0))
    return _dopri5_integrate!(ws, rhs!, y0, t0, t1, abstol, reltol; stop_cond = stop_cond)
end

# ---------------------------------------------------------------------------
# Compile @infectivity kernels if present on AdaptedSystem
# ---------------------------------------------------------------------------

function _compile_infectivity_kernels(adapted::AdaptedSystem, param_values::Dict{Any, Float64})
    kernels = Dict{Int, Any}()  # species_idx => (τ::Float64 -> Float64)
    meta = adapted.system_metadata
    if meta !== nothing
        p_sym = _param_symbol_dict(adapted, param_values)
        for (_, v) in meta.species_specs
            if v isa InfectivityKernel
                sp_idx = findfirst(==(v.species), adapted.species_names)
                if sp_idx !== nothing
                    kfn = v.kernel_fn
                    kernels[sp_idx] = τ -> Float64(kfn(p_sym, τ))
                end
            elseif v isa SpeciesSellkeSpec && v.infectivity_kernel !== nothing
                ik = v.infectivity_kernel
                sp_idx = findfirst(==(ik.species), adapted.species_names)
                if sp_idx !== nothing
                    kfn = ik.kernel_fn
                    kernels[sp_idx] = τ -> Float64(kfn(p_sym, τ))
                end
            end
        end
    end
    return kernels
end

function _get_cached_infectivity_kernels(report::CompilationReport)::Union{Nothing, Dict{Int, Any}}
    c = report.cache
    v = c.infectivity_kernels
    if v !== nothing
        d = v::Dict{Int, Any}
        return isempty(d) ? nothing : d
    end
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

@inline function _eval_hybrid_hazards!(
    gh::Vector{Float64}, er::Vector{Float64}, h_buf::Vector{Float64},
    u_eff::Vector{Float64}, u::Vector{Int},
    xc_cur::AbstractVector{Float64}, t_cur::Float64,
    driven_h_eval::_CompiledHazards{FH},
    entry_eval::_CompiledHazards{FE},
    cflow::CF,
    groups::Vector{_DrivenExitGroup},
    grp_rx_pos::Vector{Vector{Int}},
    has_driven_rxs::Bool,
    has_entries::Bool,
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    kernels::K,
    active_inf_map::AM
) where {FH, FE, CF, K, AM}
    _update_kernel_u_eff!(u_eff, u, inf_dists, has_het_inf, kernels, active_inf_map, t_cur)
    if has_driven_rxs
        driven_h_eval.eval!(h_buf, u_eff, t_cur)
    end
    nG = length(groups)
    @inbounds for g_id in 1:nG
        grp = groups[g_id]
        if u[grp.src_sp] == 0
            gh[g_id] = 0.0
        else
            acc = 0.0
            rpos = grp_rx_pos[g_id]
            for k in eachindex(rpos)
                hr = h_buf[rpos[k]]
                if hr > 0.0
                    acc += hr
                end
            end
            if CF !== Nothing && cflow.hazard_multiplier !== nothing
                m = Float64(cflow.hazard_multiplier(xc_cur, u, g_id, t_cur))
                acc *= m > 0.0 ? m : 0.0
            end
            gh[g_id] = acc
        end
    end
    if has_entries
        entry_eval.eval!(er, u_eff, t_cur)
        @inbounds for k in eachindex(er)
            if er[k] < 0.0
                er[k] = 0.0
            end
        end
    end
    return nothing
end

@inline function _total_hybrid_rate(u::Vector{Int}, groups::Vector{_DrivenExitGroup},
                                    gh::Vector{Float64}, er::Vector{Float64}, pr::Float64)::Float64
    tot = pr
    @inbounds for g in eachindex(groups)
        tot += Float64(u[groups[g].src_sp]) * gh[g]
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
    u_eff::Vector{Float64},
    u::Vector{Int},
    driven_h_eval::_CompiledHazards{FH},
    entry_eval::_CompiledHazards{FE},
    cflow::CF,
    groups::Vector{_DrivenExitGroup},
    grp_rx_pos::Vector{Vector{Int}},
    has_driven_rxs::Bool,
    has_entries::Bool,
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    kernels::K,
    active_inf_map::AM
) where {A, FH, FE, CF, K, AM}
    n_xc = length(xc)
    nG = length(groups)
    nE = length(entry_residuals)

    @inbounds for g in 1:nG
        grp = groups[g]
        q_next = _peek_group_threshold(pools[grp.class_idx], grp.group_local)
        rem_Q[g] = isfinite(q_next) ? max(0.0, q_next - Λ[g]) : Inf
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

    aug_rhs! = (dy, y, tau) -> begin
        if CF !== Nothing && n_xc > 0
            cflow.f!(dxc_buf, @view(y[1:n_xc]), u, tau)
            @inbounds for i in 1:n_xc
                dy[i] = dxc_buf[i]
            end
        end
        _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, u_eff, u, @view(y[1:n_xc]), tau,
                              driven_h_eval, entry_eval, cflow, groups, grp_rx_pos,
                              has_driven_rxs, has_entries, inf_dists, has_het_inf,
                              kernels, active_inf_map)
        @inbounds for g in 1:nG
            dy[n_xc + g] = gh_tmp[g]
        end
        @inbounds for e in 1:nE
            dy[n_xc + nG + e] = er_tmp[e]
        end
        return nothing
    end

    stop_fn = (y, tau) -> begin
        m = -Inf
        @inbounds for g in 1:nG
            rq = rem_Q[g]
            if isfinite(rq)
                v = y[n_xc + g] - rq
                if v > m
                    m = v
                end
            end
        end
        @inbounds for e in 1:nE
            v = y[n_xc + nG + e] - rem_E[e]
            if v > m
                m = v
            end
        end
        return m
    end

    res_ode = _integrate_ode_step!(ws, aug_rhs!, y0, t, t_limit, inv_alg.ode_alg,
                                   inv_alg.abstol, inv_alg.reltol; stop_cond = stop_fn)
    t_cross = res_ode.t
    y_end = res_ode.y
    if n_xc > 0
        @inbounds for i in 1:n_xc
            xc[i] = y_end[i]
        end
    end
    @inbounds for g in 1:nG
        Λ[g] += y_end[n_xc + g]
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
                v = y_end[n_xc + g] - rq
                if v > best_val
                    best_val = v
                    event_kind = :driven
                    g_star = g
                    e_star = 0
                end
            end
        end
        @inbounds for e in 1:nE
            v = y_end[n_xc + nG + e] - rem_E[e]
            if v > best_val
                best_val = v
                event_kind = :entry
                e_star = e
                g_star = 0
            end
        end
    end
    return (t_cross = t_cross, event_kind = event_kind, g_star = g_star, e_star = e_star)
end

function _step_chv!(
    inv_alg::CHVInversion{A},
    ws::_DOPRI5Workspace,
    y0::Vector{Float64},
    dxc_buf::Vector{Float64},
    xc::Vector{Float64},
    t::Float64,
    t_limit::Float64,
    chv_budget::Float64,
    chv_budget_seq::Int,
    null_draw_seq::Int,
    noise::SellkeNoise,
    gh_tmp::Vector{Float64},
    er_tmp::Vector{Float64},
    h_buf::Vector{Float64},
    u_eff::Vector{Float64},
    u::Vector{Int},
    driven_h_eval::_CompiledHazards{FH},
    entry_eval::_CompiledHazards{FE},
    cflow::CF,
    groups::Vector{_DrivenExitGroup},
    grp_rx_pos::Vector{Vector{Int}},
    has_driven_rxs::Bool,
    has_entries::Bool,
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    kernels::K,
    active_inf_map::AM
) where {A, FH, FE, CF, K, AM}
    n_xc = length(xc)
    nG = length(groups)
    nE = length(er_tmp)
    pr = inv_alg.phantom_rate

    _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, u_eff, u, xc, t,
                          driven_h_eval, entry_eval, cflow, groups, grp_rx_pos,
                          has_driven_rxs, has_entries, inf_dists, has_het_inf,
                          kernels, active_inf_map)
    λ0 = _total_hybrid_rate(u, groups, gh_tmp, er_tmp, pr)

    if λ0 <= 0.0 && pr == 0.0 && CF === Nothing
        return (t_cross = t_limit, event_kind = :limit, g_star = 0, e_star = 0,
                chv_budget = chv_budget, chv_budget_seq = chv_budget_seq,
                null_draw_seq = null_draw_seq)
    end

    y0[1] = t
    if n_xc > 0
        @inbounds for i in 1:n_xc
            y0[1 + i] = xc[i]
        end
    end
    ε_floor = pr > 0.0 ? 0.0 : 1e-14

    chv_rhs! = (dy, y, s_var) -> begin
        t_cal = y[1]
        xc_v = @view(y[2:(1 + n_xc)])
        _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, u_eff, u, xc_v, t_cal,
                              driven_h_eval, entry_eval, cflow, groups, grp_rx_pos,
                              has_driven_rxs, has_entries, inf_dists, has_het_inf,
                              kernels, active_inf_map)
        λ_tot = _total_hybrid_rate(u, groups, gh_tmp, er_tmp, pr)
        λ_safe = λ_tot > ε_floor ? λ_tot : ε_floor
        inv_λ = 1.0 / λ_safe
        dy[1] = inv_λ
        if CF !== Nothing && n_xc > 0
            cflow.f!(dxc_buf, xc_v, u, t_cal)
            @inbounds for i in 1:n_xc
                dy[1 + i] = dxc_buf[i] * inv_λ
            end
        end
        return nothing
    end

    chv_stop = (y, s_var) -> y[1] - t_limit

    res_chv = _integrate_ode_step!(ws, chv_rhs!, y0, 0.0, chv_budget, inv_alg.ode_alg,
                                   inv_alg.abstol, inv_alg.reltol; stop_cond = chv_stop)
    y_end = res_chv.y
    if res_chv.hit || y_end[1] >= t_limit - 1e-13
        chv_budget_new = max(0.0, chv_budget - res_chv.t)
        if n_xc > 0
            @inbounds for i in 1:n_xc
                xc[i] = y_end[1 + i]
            end
        end
        return (t_cross = t_limit, event_kind = :limit, g_star = 0, e_star = 0,
                chv_budget = chv_budget_new, chv_budget_seq = chv_budget_seq,
                null_draw_seq = null_draw_seq)
    else
        t_cross = y_end[1]
        if n_xc > 0
            @inbounds for i in 1:n_xc
                xc[i] = y_end[1 + i]
            end
        end
        chv_budget_seq += 1
        chv_budget_new = draw_exp(noise, LANE_CHANNEL, 900_001, 0, chv_budget_seq)

        _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, u_eff, u, xc, t_cross,
                              driven_h_eval, entry_eval, cflow, groups, grp_rx_pos,
                              has_driven_rxs, has_entries, inf_dists, has_het_inf,
                              kernels, active_inf_map)
        λ_tot = _total_hybrid_rate(u, groups, gh_tmp, er_tmp, pr)
        event_kind = :null
        g_star = 0
        e_star = 0
        if λ_tot > 0.0
            null_draw_seq += 1
            u_pick = draw_uniform(noise, LANE_NULL, null_draw_seq, 0, 1) * λ_tot
            acc = 0.0
            picked = false
            @inbounds for g in 1:nG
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
                chv_budget = chv_budget_new, chv_budget_seq = chv_budget_seq,
                null_draw_seq = null_draw_seq)
    end
end

function _step_thinning!(
    inv_alg::ThinningInversion{B},
    ws_xc::Union{Nothing, _DOPRI5Workspace},
    xc::Vector{Float64},
    t::Float64,
    t_limit::Float64,
    null_draw_seq::Int,
    n_null_jumps::Int,
    noise::SellkeNoise,
    gh_tmp::Vector{Float64},
    er_tmp::Vector{Float64},
    h_buf::Vector{Float64},
    u_eff::Vector{Float64},
    u::Vector{Int},
    driven_h_eval::_CompiledHazards{FH},
    entry_eval::_CompiledHazards{FE},
    cflow::CF,
    groups::Vector{_DrivenExitGroup},
    grp_rx_pos::Vector{Vector{Int}},
    has_driven_rxs::Bool,
    has_entries::Bool,
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    kernels::K,
    active_inf_map::AM
) where {B, FH, FE, CF, K, AM}
    n_xc = length(xc)
    nG = length(groups)
    nE = length(er_tmp)
    t_win_start = t
    xc_rhs! = (CF !== Nothing && n_xc > 0) ? ((dy, y, tau) -> cflow.f!(dy, y, u, tau)) : nothing

    while t_win_start < t_limit
        t_win_end = min(t_limit, t_win_start + inv_alg.window)
        λ_bar = Float64(inv_alg.upper_bound(xc, u, t_win_start, t_win_end))
        (isfinite(λ_bar) && λ_bar >= 0.0) ||
            throw(DomainError(λ_bar, "ThinningInversion upper_bound must be finite and >= 0."))
        if λ_bar == 0.0
            if CF !== Nothing && n_xc > 0
                res_xc = _dopri5_integrate!(ws_xc::_DOPRI5Workspace, xc_rhs!, xc, t_win_start, t_win_end, 1e-9, 1e-7)
                copyto!(xc, res_xc.y)
            end
            t_win_start = t_win_end
            continue
        end
        null_draw_seq += 1
        dt_cand = draw_exp(noise, LANE_NULL, null_draw_seq, 0, 1) / λ_bar
        t_cand = t_win_start + dt_cand
        if t_cand > t_win_end
            if CF !== Nothing && n_xc > 0
                res_xc = _dopri5_integrate!(ws_xc::_DOPRI5Workspace, xc_rhs!, xc, t_win_start, t_win_end, 1e-9, 1e-7)
                copyto!(xc, res_xc.y)
            end
            t_win_start = t_win_end
            continue
        end
        if CF !== Nothing && n_xc > 0
            res_xc = _dopri5_integrate!(ws_xc::_DOPRI5Workspace, xc_rhs!, xc, t_win_start, t_cand, 1e-9, 1e-7)
            copyto!(xc, res_xc.y)
        end
        _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, u_eff, u, xc, t_cand,
                              driven_h_eval, entry_eval, cflow, groups, grp_rx_pos,
                              has_driven_rxs, has_entries, inf_dists, has_het_inf,
                              kernels, active_inf_map)
        λ_true = _total_hybrid_rate(u, groups, gh_tmp, er_tmp, 0.0)
        if λ_true > λ_bar * (1.0 + 1e-12)
            throw(DomainError(λ_true, "ThinningInversion bound violation detected at candidate t=$t_cand: true hazard λ=$λ_true > upper bound λ_bar=$λ_bar (ADR-007)."))
        end
        u_acc = draw_uniform(noise, LANE_NULL, null_draw_seq, 1, 1) * λ_bar
        if u_acc <= λ_true
            acc = 0.0
            event_kind = :limit
            g_star = 0
            e_star = 0
            picked = false
            @inbounds for g in 1:nG
                w = Float64(u[groups[g].src_sp]) * gh_tmp[g]
                acc += w
                if !picked && u_acc <= acc && w > 0.0
                    event_kind = :driven
                    g_star = g
                    picked = true
                end
            end
            @inbounds for e in 1:nE
                w = er_tmp[e]
                acc += w
                if !picked && u_acc <= acc && w > 0.0
                    event_kind = :entry
                    e_star = e
                    picked = true
                end
            end
            return (t_cross = t_cand, event_kind = event_kind, g_star = g_star, e_star = e_star,
                    null_draw_seq = null_draw_seq, n_null_jumps = n_null_jumps)
        else
            n_null_jumps += 1
            t_win_start = t_cand
        end
    end
    return (t_cross = t_limit, event_kind = :limit, g_star = 0, e_star = 0,
            null_draw_seq = null_draw_seq, n_null_jumps = n_null_jumps)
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
end

function _hybrid_inner_loop!(
    inv_alg::IA,
    cflow::CF,
    driven_h_eval::_CompiledHazards{FH},
    entry_eval::_CompiledHazards{FE},
    kernels::K,
    active_inf_map::AM,
    adapted::AdaptedSystem,
    sc::StructuralClassification,
    plan::_DrivenPlan,
    auto_exits_vec::Vector{Union{Nothing, CompiledAutonomousExit}},
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    pools::Vector{_DrivenClassPool},
    event_heap::BinaryMinHeap{_AutoEvent},
    noise::SellkeNoise,
    u::Vector{Int},
    u_eff::Vector{Float64},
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
    outcome_w::Vector{Float64},
    ws_ode::Union{Nothing, _DOPRI5Workspace},
    y0_buf::Vector{Float64},
    rem_Q::Vector{Float64},
    rem_E::Vector{Float64},
    dxc_buf::Vector{Float64},
    ts::Vector{Float64},
    us::Vector{Vector{Int}},
    save_grid::Union{Nothing, Vector{Float64}},
    save_events::Bool,
    ev_times::Union{Nothing, Vector{Float64}},
    ev_rxs::Union{Nothing, Vector{Int}},
    ivs::Vector{ScheduledIntervention},
    t_end::Float64,
    maxevents::Int,
    st::_HybridLoopCounters
)::Bool where {IA <: AbstractHazardInversion, CF, FH, FE, K, AM}
    groups = plan.groups
    groups_by_class = plan.groups_by_class
    driven_to_class_vec = plan.driven_to_class_vec
    grp_rx_pos = plan.grp_rx_pos
    entry_rxs = plan.entry_rxs
    is_auto = plan.is_auto
    reactions = adapted.reactions
    n_xc = length(xc)
    nG = length(groups)
    has_driven_rxs = !isempty(plan.driven_rx_list)
    has_entries = !isempty(entry_rxs)
    has_kernels = (K !== Nothing)
    is_aggregate_inverter = (IA <: CHVInversion) || (IA <: ThinningInversion)

    while st.t < t_end
        t = st.t
        t_auto = isempty(event_heap) ? Inf : first(event_heap).time
        t_iv = st.iv_cursor <= length(ivs) ? ivs[st.iv_cursor].time : Inf
        t_limit = min(t_end, t_auto, t_iv)

        t_cross = t_limit
        event_kind = :limit
        g_star = 0
        e_star = 0

        if t_limit > t
            if IA <: CalendarTimeInversion
                step_r = _step_calendar_time!(
                    inv_alg, ws_ode::_DOPRI5Workspace, y0_buf, rem_Q, rem_E, dxc_buf,
                    xc, Λ, entry_residuals, pools, t, t_limit,
                    gh_tmp, er_tmp, h_buf, u_eff, u,
                    driven_h_eval, entry_eval, cflow, groups, grp_rx_pos,
                    has_driven_rxs, has_entries, inf_dists, has_het_inf,
                    kernels, active_inf_map
                )
                t_cross = step_r.t_cross
                event_kind = step_r.event_kind
                g_star = step_r.g_star
                e_star = step_r.e_star

            elseif IA <: AnalyticInversion
                best_t = t_limit
                for g in 1:nG
                    u[groups[g].src_sp] > 0 || continue
                    q_next = _peek_group_threshold(pools[groups[g].class_idx], groups[g].group_local)
                    isfinite(q_next) || continue
                    Δ = max(0.0, q_next - Λ[g])
                    tot_inc = Float64(inv_alg.cum_hazard_fn(u, g, t, best_t))
                    if tot_inc >= Δ
                        tg = if inv_alg.inv_cum_hazard_fn !== nothing
                            Float64(inv_alg.inv_cum_hazard_fn(u, g, t, Δ))
                        else
                            let cum_fn = inv_alg.cum_hazard_fn, u_c = u, g_c = g, t_c = t, Δ_c = Δ
                                Roots.find_zero(s -> Float64(cum_fn(u_c, g_c, t_c, s)) - Δ_c,
                                                (t_c, best_t), Roots.AlefeldPotraShi();
                                                xatol = inv_alg.abstol, xrtol = inv_alg.reltol)
                            end
                        end
                        if tg <= best_t
                            best_t = tg
                            event_kind = :driven
                            g_star = g
                        end
                    end
                end
                t_cross = best_t
                for g in 1:nG
                    if u[groups[g].src_sp] > 0
                        Λ[g] += Float64(inv_alg.cum_hazard_fn(u, g, t, t_cross))
                    end
                end

            elseif IA <: QuadratureInversion
                bps = Float64[bp for bp in inv_alg.breakpoints if t < bp < t_limit]
                best_t = t_limit
                quad_group = (g::Int, a::Float64, b::Float64) -> begin
                    b <= a && return 0.0
                    pts = Float64[a]
                    for bp in bps
                        if a < bp < b
                            push!(pts, bp)
                        end
                    end
                    push!(pts, b)
                    acc = 0.0
                    for pi in 1:(length(pts) - 1)
                        acc += _sellke_quadrature(s -> begin
                            _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, u_eff, u, xc, s,
                                                  driven_h_eval, entry_eval, cflow, groups, grp_rx_pos,
                                                  has_driven_rxs, has_entries, inf_dists, has_het_inf,
                                                  kernels, active_inf_map)
                            gh_tmp[g]
                        end, pts[pi], pts[pi + 1]; abstol = inv_alg.abstol, reltol = inv_alg.reltol)
                    end
                    return acc
                end
                for g in 1:nG
                    u[groups[g].src_sp] > 0 || continue
                    q_next = _peek_group_threshold(pools[groups[g].class_idx], groups[g].group_local)
                    isfinite(q_next) || continue
                    Δ = max(0.0, q_next - Λ[g])
                    tot_inc = quad_group(g, t, best_t)
                    if tot_inc >= Δ
                        tg = Roots.find_zero(s -> quad_group(g, t, s) - Δ,
                                             (t, best_t), Roots.Bisection();
                                             xatol = inv_alg.abstol, xrtol = inv_alg.reltol)
                        if tg <= best_t
                            best_t = tg
                            event_kind = :driven
                            g_star = g
                        end
                    end
                end
                t_cross = best_t
                for g in 1:nG
                    if u[groups[g].src_sp] > 0
                        Λ[g] += quad_group(g, t, t_cross)
                    end
                end

            elseif IA <: CHVInversion
                step_r = _step_chv!(
                    inv_alg, ws_ode::_DOPRI5Workspace, y0_buf, dxc_buf,
                    xc, t, t_limit, st.chv_budget, st.chv_budget_seq, st.null_draw_seq, noise,
                    gh_tmp, er_tmp, h_buf, u_eff, u,
                    driven_h_eval, entry_eval, cflow, groups, grp_rx_pos,
                    has_driven_rxs, has_entries, inf_dists, has_het_inf,
                    kernels, active_inf_map
                )
                t_cross = step_r.t_cross
                event_kind = step_r.event_kind
                g_star = step_r.g_star
                e_star = step_r.e_star
                st.chv_budget = step_r.chv_budget
                st.chv_budget_seq = step_r.chv_budget_seq
                st.null_draw_seq = step_r.null_draw_seq

            elseif IA <: ThinningInversion
                step_r = _step_thinning!(
                    inv_alg, ws_ode, xc, t, t_limit,
                    st.null_draw_seq, st.n_null_jumps, noise,
                    gh_tmp, er_tmp, h_buf, u_eff, u,
                    driven_h_eval, entry_eval, cflow, groups, grp_rx_pos,
                    has_driven_rxs, has_entries, inf_dists, has_het_inf,
                    kernels, active_inf_map
                )
                t_cross = step_r.t_cross
                event_kind = step_r.event_kind
                g_star = step_r.g_star
                e_star = step_r.e_star
                st.null_draw_seq = step_r.null_draw_seq
                st.n_null_jumps = step_r.n_null_jumps
            else
                error("Unsupported hazard inversion backend `$(typeof(inv_alg))`.")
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
        if n_xc > 0
            push!(xc_ts, t)
            push!(xc_vals, copy(xc))
        end

        if event_kind === :null
            st.n_null_jumps += 1
            continue
        end

        fired_rx = 0
        state_changed = false

        if event_kind === :driven
            grp = groups[g_star]
            eid = if is_aggregate_inverter
                rk = agg_rank[g_star]
                agg_rank[g_star] += 1
                pack_entity_id(grp.class_idx, rk)
            else
                _, e_pop = _pop_group_individual!(pools[grp.class_idx], grp.group_local, noise)
                e_pop
            end

            n_out = length(grp.outcome_nets)
            out_idx = 1
            if n_out > 1
                _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, u_eff, u, xc, t,
                                      driven_h_eval, entry_eval, cflow, groups, grp_rx_pos,
                                      has_driven_rxs, has_entries, inf_dists, has_het_inf,
                                      kernels, active_inf_map)
                rpos = grp_rx_pos[g_star]
                for oi in 1:n_out
                    w = 0.0
                    for local_ri in grp.outcome_rx_groups[oi]
                        w += max(0.0, h_buf[rpos[local_ri]])
                    end
                    outcome_w[oi] = w
                end
                out_idx = draw_categorical(noise, @view(outcome_w[1:n_out]), eid, 1, 1)
            end
            fired_rx = grp.rx_idxs[grp.outcome_rx_groups[out_idx][1]]
            net = grp.outcome_nets[out_idx]
            dest = grp.outcome_dests[out_idx]
            @inbounds for (si, dn) in net
                u[si] += dn
            end
            state_changed = true
            if CF !== Nothing && cflow.jump_affect! !== nothing
                cflow.jump_affect!(xc, u, fired_rx, t)
            end

            if dest !== nothing
                if is_auto[dest]
                    spec = auto_exits_vec[dest]
                    has_k_dest = has_kernels && haskey(kernels, dest)
                    if !has_het_inf
                        ι = 1.0
                    else
                        d_inf = inf_dists[dest]
                        if d_inf === nothing
                            ι = 1.0
                        else
                            ι = draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                            if !has_k_dest
                                u_eff[dest] += ι
                            end
                        end
                    end
                    if has_k_dest
                        active_inf_map[eid] = _ActiveInfective(eid, dest, t, 0.0, ι)
                    end
                    if spec !== nothing && spec.policy !== :absorbing
                        τ, u_next, rx_next = _sample_autonomous_hop_int(noise, spec, eid, 1)
                        if isfinite(τ)
                            st.ev_seq += 1
                            push!(event_heap, _AutoEvent(t + τ, st.ev_seq, eid, dest, u_next, rx_next, 1, ι, t))
                        end
                    end
                elseif !is_aggregate_inverter
                    dest_c = driven_to_class_vec[dest]
                    if dest_c != 0
                        _insert_reentrant!(pools[dest_c], Λ, groups_by_class[dest_c], noise)
                    end
                end
            end

        elseif event_kind === :entry
            r_idx = entry_rxs[e_star]
            fired_rx = r_idx
            rx = reactions[r_idx]
            @inbounds for (si, dn) in rx.net
                u[si] += dn
            end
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
                if !is_aggregate_inverter && dest_c != 0
                    _insert_reentrant!(pools[dest_c], Λ, groups_by_class[dest_c], noise)
                elseif is_auto[dest]
                    st.entry_agent_seq += 1
                    eid = pack_entity_id(20000, st.entry_agent_seq)
                    spec = auto_exits_vec[dest]
                    has_k_dest = has_kernels && haskey(kernels, dest)
                    if !has_het_inf
                        ι = 1.0
                    else
                        d_inf = inf_dists[dest]
                        if d_inf === nothing
                            ι = 1.0
                        else
                            ι = draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                            if !has_k_dest
                                u_eff[dest] += ι
                            end
                        end
                    end
                    if has_k_dest
                        active_inf_map[eid] = _ActiveInfective(eid, dest, t, 0.0, ι)
                    end
                    if spec !== nothing && spec.policy !== :absorbing
                        τ, u_next, rx_next = _sample_autonomous_hop_int(noise, spec, eid, 1)
                        if isfinite(τ)
                            st.ev_seq += 1
                            push!(event_heap, _AutoEvent(t + τ, st.ev_seq, eid, dest, u_next, rx_next, 1, ι, t))
                        end
                    end
                end
            end

        else
            # event_kind === :limit -> scheduled intervention, autonomous event, or t_end
            if st.iv_cursor <= length(ivs) && t >= ivs[st.iv_cursor].time - 1e-13 && ivs[st.iv_cursor].time <= t_auto
                return true  # pause for ScheduledIntervention parameter recompilation
            elseif !isempty(event_heap) && t >= first(event_heap).time - 1e-13 && first(event_heap).time <= t_end
                ev = pop!(event_heap)
                fired_rx = ev.rx_idx
                rx = reactions[fired_rx]
                @inbounds for (si, dn) in rx.net
                    u[si] += dn
                end
                state_changed = true
                if has_het_inf && inf_dists[ev.src_u] !== nothing && !(has_kernels && haskey(kernels, ev.src_u))
                    u_eff[ev.src_u] = u[ev.src_u] == 0 ? 0.0 : max(0.0, u_eff[ev.src_u] - ev.infectivity)
                end
                if has_kernels
                    delete!(active_inf_map, ev.entity_id)
                end
                if CF !== Nothing && cflow.jump_affect! !== nothing
                    cflow.jump_affect!(xc, u, fired_rx, t)
                end
                dest = ev.dest_v
                if dest != 0
                    if is_auto[dest]
                        spec = auto_exits_vec[dest]
                        has_k_dest = has_kernels && haskey(kernels, dest)
                        if !has_het_inf
                            ι = 1.0
                        else
                            d_inf = inf_dists[dest]
                            if d_inf === nothing
                                ι = 1.0
                            else
                                ι = draw_from_dist(noise, LANE_HET_INF, d_inf, ev.entity_id, dest, 1)
                                if !has_k_dest
                                    u_eff[dest] += ι
                                end
                            end
                        end
                        if has_k_dest
                            active_inf_map[ev.entity_id] = _ActiveInfective(ev.entity_id, dest, t, 0.0, ι)
                        end
                        if spec !== nothing && spec.policy !== :absorbing
                            next_hop = ev.hop_step + 1
                            τ, u_next, rx_next = _sample_autonomous_hop_int(noise, spec, ev.entity_id, next_hop)
                            if isfinite(τ)
                                st.ev_seq += 1
                                push!(event_heap, _AutoEvent(t + τ, st.ev_seq, ev.entity_id, dest, u_next, rx_next, next_hop, ι, t))
                            end
                        end
                    elseif !is_aggregate_inverter
                        dest_c = driven_to_class_vec[dest]
                        if dest_c != 0
                            _insert_reentrant!(pools[dest_c], Λ, groups_by_class[dest_c], noise)
                        end
                    end
                end
            else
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
            st.n_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t)
                push!(ev_rxs::Vector{Int}, fired_rx)
            end
            if save_grid === nothing
                push!(ts, t)
                push!(us, copy(u))
            else
                while st.save_cursor <= length(save_grid) && save_grid[st.save_cursor] <= t
                    push!(ts, save_grid[st.save_cursor])
                    push!(us, copy(u))
                    st.save_cursor += 1
                end
            end
            if st.n_events >= maxevents
                st.retcode = SciMLBase.ReturnCode.MaxIters
                return false
            end
        end
    end

    return false
end

function _simulate_hybrid(report::CompilationReport,
                          u0::Vector{Int},
                          tspan::Tuple{Float64, Float64},
                          alg::SellkeHybrid;
                          noise::SellkeNoise,
                          saveat = nothing,
                          save_events::Bool = false,
                          maxevents::Int = 10_000_000,
                          initial_condition = :fresh,
                          exit_grouping::Symbol = :role)
    validate_initial_condition(initial_condition)
    inv_alg = alg.inversion
    cflow = alg.continuous_flow

    # Strict contract & structural guards (ADR-007)
    if inv_alg isa CHVInversion && report.equivalence === :coupled
        throw(ArgumentError("CHVInversion is a count-law backend and does not satisfy `equivalence = :coupled` (ADR-007). Use `CalendarTimeInversion()` or `AnalyticInversion()` for coupled replay."))
    end
    if inv_alg isa QuadratureInversion && cflow !== nothing
        throw(ArgumentError("QuadratureInversion is restricted strictly to `xc`-free hazards (ADR-007); cannot be combined with a `ContinuousFlow`. Use `CalendarTimeInversion()` or `CHVInversion()`."))
    end
    if report.level === :rtc || report.level === :unsupported
        throw(ArgumentError("SellkeHybrid requires a `:final_size` or `:trajectory` model; got `:$(report.level)`."))
    end

    t0, t_end = tspan
    (isfinite(t0) && isfinite(t_end) && t_end >= t0) ||
        throw(ArgumentError("SellkeHybrid requires finite tspan `(t0, t_end)` with `t_end >= t0` (mandatory horizon cutoff per ADR-007)."))

    sc = report.structural
    adapted = sc.adapted
    n_sp = length(adapted.species)
    length(u0) == n_sp || throw(ArgumentError("u0 length mismatch."))

    auto_exits_vec = _get_cached_auto_exits_vec(report)
    sus_dists, inf_dists = _get_cached_het_dists(report)
    has_het_inf = any(!isnothing, inf_dists)
    kernels = _get_cached_infectivity_kernels(report)
    plan = _get_cached_driven_plan(report, exit_grouping)

    active_driven = plan.active_driven
    groups = plan.groups
    groups_by_class = plan.groups_by_class
    driven_rx_list = plan.driven_rx_list
    entry_rxs = plan.entry_rxs

    driven_h_eval = plan.driven_h_eval
    entry_eval = plan.entry_eval
    h_buf = Vector{Float64}(undef, length(driven_rx_list))

    # Continuous state xc (empty vector if xc-free)
    n_xc = cflow === nothing ? 0 : length(cflow.u0)
    xc = cflow === nothing ? Float64[] : copy(cflow.u0)
    xc_ts = Float64[t0]
    xc_vals = Vector{Float64}[copy(xc)]

    # Discrete state u & effective infectivity u_eff
    u = copy(u0)
    u_eff = Vector{Float64}(undef, n_sp)
    @inbounds for i in 1:n_sp
        u_eff[i] = Float64(u0[i])
    end
    if has_het_inf || kernels !== nothing
        for u_idx in sc.autonomous
            if inf_dists[u_idx] !== nothing || (kernels !== nothing && haskey(kernels, u_idx))
                u_eff[u_idx] = 0.0
            end
        end
    end
    active_inf_map = kernels === nothing ? nothing : Dict{UInt64, _ActiveInfective}()

    is_aggregate_inverter = (inv_alg isa CHVInversion) || (inv_alg isa ThinningInversion)
    nD = length(active_driven)
    nG = length(groups)
    nE = length(entry_rxs)

    Λ = zeros(Float64, nG)
    entry_residuals = isempty(entry_rxs) ? Float64[] :
        Float64[draw_exp(noise, LANE_CHANNEL, entry_rxs[k], 0, 1) for k in 1:nE]
    entry_fire_idx = isempty(entry_rxs) ? Int[] : ones(Int, nE)

    pools = if is_aggregate_inverter
        _DrivenClassPool[]
    else
        ps = Vector{_DrivenClassPool}(undef, nD)
        for c_idx in 1:nD
            d_sp = active_driven[c_idx]
            g_ids = groups_by_class[c_idx]
            na = u0[d_sp]
            d_sus = sus_dists[d_sp]
            if length(g_ids) == 1 && d_sus === nothing
                q1 = na > 0 ? draw_exp(noise, LANE_Q_ORD, c_idx, 0, 1) / Float64(na) : Inf
                ps[c_idx] = _DrivenClassPool(
                    c_idx, d_sp, :lazy_ord, nothing,
                    na, 0, q1, BinaryMinHeap{Tuple{Float64, Int}}(), 0,
                    0, nothing, BinaryMinHeap{Tuple{Float64, Int}}[]
                )
            else
                active_ag = Dict{Int, Float64}()
                g_heaps = [BinaryMinHeap{Tuple{Float64, Int}}() for _ in eachindex(g_ids)]
                for ag in 1:na
                    α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, c_idx, 0, ag)
                    active_ag[ag] = α
                    for g_loc in eachindex(g_ids)
                        e = draw_exp(noise, LANE_Q_IND, c_idx, g_loc - 1, ag)
                        q = g_loc == 1 ? (α > 0.0 ? e / α : Inf) : e
                        push!(g_heaps[g_loc], (q, ag))
                    end
                end
                ps[c_idx] = _DrivenClassPool(
                    c_idx, d_sp, :per_agent, d_sus,
                    na, 0, Inf, BinaryMinHeap{Tuple{Float64, Int}}(), 0,
                    na, active_ag, g_heaps
                )
            end
        end
        ps
    end

    # Initialize autonomous founders
    event_heap = BinaryMinHeap{_AutoEvent}()
    ev_seq = 0
    founder_seq = 0
    auto_init_order = (report.level === :final_size && report.level1 !== nothing) ?
                      report.level1.autonomous : sc.autonomous
    for u_idx in auto_init_order
        spec = auto_exits_vec[u_idx]
        has_k = kernels !== nothing && haskey(kernels, u_idx)
        for occ_idx in 1:u0[u_idx]
            founder_seq += 1
            eid = pack_entity_id(0, founder_seq)
            d_inf = has_het_inf ? inf_dists[u_idx] : nothing
            ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, u_idx, 1)
            if d_inf !== nothing && !has_k
                u_eff[u_idx] += ι
            end
            if has_k
                init_age = (initial_condition isa InitialHistory &&
                            haskey(initial_condition.ages, adapted.species_names[u_idx]) &&
                            occ_idx <= length(initial_condition.ages[adapted.species_names[u_idx]])) ?
                           initial_condition.ages[adapted.species_names[u_idx]][occ_idx] : 0.0
                active_inf_map[eid] = _ActiveInfective(eid, u_idx, t0, init_age, ι)
            end
            if spec !== nothing && spec.policy !== :absorbing
                τ, u_next, rx_idx = sample_initial_autonomous_hop(
                    noise, spec, initial_condition, adapted.species_names[u_idx], occ_idx, eid
                )
                if isfinite(τ)
                    ev_seq += 1
                    push!(event_heap, _AutoEvent(t0 + τ, ev_seq, eid, u_idx, _dest_to_int(u_next), rx_idx, 1, ι, t0))
                end
            end
        end
    end

    # Prepare saveat schedule
    save_grid = if saveat === nothing
        nothing
    else
        grid = sort!(Float64[Float64(x) for x in saveat])
        filter!(x -> t0 <= x <= t_end, grid)
        grid
    end
    save_cursor = 1

    ts = Float64[]
    us = Vector{Vector{Int}}()
    if save_grid === nothing
        push!(ts, t0)
        push!(us, copy(u))
    else
        while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t0
            push!(ts, save_grid[save_cursor])
            push!(us, copy(u))
            save_cursor += 1
        end
    end

    ev_times = save_events ? Float64[] : nothing
    ev_rxs   = save_events ? Int[]     : nothing

    ivs = isempty(alg.interventions) ? ScheduledIntervention[] :
          ScheduledIntervention[iv for iv in alg.interventions if t0 < iv.time <= t_end]
    n_ivs_applied = 0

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
        n_chv = 1 + n_xc
        (_DOPRI5Workspace(n_chv), Vector{Float64}(undef, n_chv),
         Float64[], Float64[], Vector{Float64}(undef, n_xc))
    elseif inv_alg isa ThinningInversion && n_xc > 0
        (_DOPRI5Workspace(n_xc), Float64[], Float64[], Float64[], Float64[])
    else
        (nothing, Float64[], Float64[], Float64[], Float64[])
    end

    chv_budget = inv_alg isa CHVInversion ? draw_exp(noise, LANE_CHANNEL, 900_001, 0, 1) : 0.0
    st = _HybridLoopCounters(t0, ev_seq, save_cursor, 1, 0, 0, 0, 0,
                             chv_budget, 1, SciMLBase.ReturnCode.Success)

    cur_pvals = nothing
    driven_h_exprs = nothing
    entry_p_exprs = nothing

    while true
        paused_iv = _hybrid_inner_loop!(
            inv_alg, cflow, driven_h_eval, entry_eval, kernels, active_inf_map,
            adapted, sc, plan, auto_exits_vec, inf_dists, has_het_inf,
            pools, event_heap, noise, u, u_eff, xc, xc_ts, xc_vals,
            Λ, entry_residuals, entry_fire_idx, agg_rank,
            gh_tmp, er_tmp, h_buf, outcome_w,
            ws_ode, y0_buf, rem_Q, rem_E, dxc_buf,
            ts, us, save_grid, save_events, ev_times, ev_rxs,
            ivs, t_end, maxevents, st
        )
        paused_iv || break

        # Apply ScheduledIntervention and recompile local hazard evaluators without touching report.cache
        iv = ivs[st.iv_cursor]
        st.iv_cursor += 1
        n_ivs_applied += 1
        if cur_pvals === nothing
            cur_pvals = copy(report.param_values)
            driven_h_exprs = Any[sc.per_capita_hazards[r] for r in driven_rx_list]
            entry_p_exprs = Any[adapted.reactions[r].propensity_expr for r in entry_rxs]
        end
        for (psym, pval) in iv.updates
            p_idx = findfirst(==(psym), adapted.parameter_names)
            p_idx === nothing && throw(ArgumentError("ScheduledIntervention parameter `:$psym` not found in system."))
            cur_pvals[adapted.parameters[p_idx]] = pval
        end
        driven_h_eval = _compile_hazard_functions(adapted, driven_h_exprs, cur_pvals)
        entry_eval = _compile_hazard_functions(adapted, entry_p_exprs, cur_pvals)
        k_new = _compile_infectivity_kernels(adapted, cur_pvals)
        kernels = isempty(k_new) ? nothing : k_new
        if kernels !== nothing && active_inf_map === nothing
            active_inf_map = Dict{UInt64, _ActiveInfective}()
        end
    end

    # Ensure final saveat points flushed
    if save_grid !== nothing
        while st.save_cursor <= length(save_grid)
            push!(ts, save_grid[st.save_cursor])
            push!(us, copy(u))
            st.save_cursor += 1
        end
    elseif ts[end] < t_end && st.retcode == SciMLBase.ReturnCode.Success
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
        final_Λ[key] = Λ[g_id]
    end
    ledger = save_events ? EventLedger(ev_times, ev_rxs) : nothing

    return (t = ts, u = us, retcode = st.retcode, events = ledger, n_events = st.n_events,
            rebase_count = 0, min_margin = Inf,
            severity = Dict{Symbol, Float64}(), final_pressure = final_Λ,
            hybrid_metadata = hmeta)
end
