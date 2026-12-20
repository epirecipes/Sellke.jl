# ===========================================================================
# Passage-Time Specifications, Exit Policies & Markovian Surrogates
# (ADR-001, ADR-003, ADR-006)
# ===========================================================================

"""
    AbstractExitPolicy

Abstract supertype for multi-exit autonomous compartment semantics (ADR-003).
"""
abstract type AbstractExitPolicy end

"""
    CompetingRisks()

Independent latent failure-time clocks: `τ = min_k τ_k`, winning exit `argmin_k τ_k`
(with deterministic reaction-order tie-breaking for atoms/fixed deadlines).
Default semantics for multiple bare `~ Dist` exits from an autonomous compartment.
"""
struct CompetingRisks <: AbstractExitPolicy end

"""
    BranchingSojourn()

Routing-then-sojourn semantics: draw destination `k ~ Categorical(p)` first, then
draw conditional sojourn time `τ ~ D_k`. Declared via `@branch` in `@sellke_network`.
"""
struct BranchingSojourn <: AbstractExitPolicy end

"""
    PassageSpec

Passage-time specification attached to a single autonomous reaction.
If `time_dependent == true`, `dist_fn` takes `(p_sym::Dict{Symbol,Float64}, t_enter::Float64)`
and evaluates the dwell distribution at the occupant's compartment entry time `t_enter`.
"""
struct PassageSpec
    rx_tag::Symbol
    source::Symbol
    dest::Union{Symbol, Nothing}
    dist_fn::Any                   # (p_sym) or (p_sym, t_enter) -> UnivariateDistribution
    param_syms::Vector{Symbol}
    explicit_mean_rate::Any        # nothing or (Dict{Symbol,Float64} -> Float64)
    label::String
    time_dependent::Bool
end

PassageSpec(rx_tag::Symbol, source::Symbol, dest::Union{Symbol, Nothing},
            dist_fn, param_syms::Vector{Symbol}, explicit_mean_rate, label::String) =
    PassageSpec(rx_tag, source, dest, dist_fn, param_syms, explicit_mean_rate, label, false)

function PassageSpec(d::UnivariateDistribution; rx_tag::Symbol = :direct,
                     source::Symbol = :_, dest::Union{Symbol, Nothing} = nothing,
                     label::String = string(d))
    return PassageSpec(rx_tag, source, dest, _ -> d, Symbol[], nothing, label, false)
end

function PassageSpec(fn::Function; rx_tag::Symbol = :direct,
                     source::Symbol = :_, dest::Union{Symbol, Nothing} = nothing,
                     params::Vector{Symbol} = Symbol[],
                     mean_rate = nothing, label::String = "parametric",
                     time_dependent::Bool = false)
    return PassageSpec(rx_tag, source, dest, fn, params, mean_rate, label, time_dependent)
end

"""
    ThresholdSpec

Generalized threshold distribution `[threshold = Dist]` attached to a driven reaction.
Instead of the default Sellke unit-exponential threshold `Q_i ~ Exp(1)`, each occupant
draws a physiological-time threshold `M_i ~ Dist` and exits when the cumulative
integrated rate `Λ_g(t) - Λ_g(t_enter) = M_i` (supporting Nisbet & Gurney 1983 Type-3/Type-5
state-dependent delays and Blythe, Nisbet & Gurney 1984 distributed maturation periods).
"""
struct ThresholdSpec
    rx_tag::Symbol
    source::Symbol
    dest::Union{Symbol, Nothing}
    dist_fn::Any                   # Dict{Symbol,Float64} -> UnivariateDistribution
    param_syms::Vector{Symbol}
    label::String
end

"""
    BranchSpec

Explicit `@branch` (BranchingSojourn) group for an autonomous compartment `source`.
"""
struct BranchSpec
    source::Symbol
    rx_tags::Vector{Symbol}
    dests::Vector{Union{Symbol, Nothing}}
    weight_fns::Vector{Any}        # Dict{Symbol,Float64} -> Float64
    dist_fns::Vector{Any}          # Dict{Symbol,Float64} -> UnivariateDistribution
    param_syms::Vector{Symbol}
    label::String
end

"""
    InfectivityKernel

Age-of-infection infectivity profile `λ_I(τ)` declared via `@infectivity I(τ) = ...`
in `@sellke_network` (Milestone 3 / Kermack–McKendrick / Ball 2026 renewal models).
"""
struct InfectivityKernel
    species::Symbol
    kernel_fn::Any                 # (p_sym::Dict{Symbol,Float64}, τ::Float64) -> Float64
    param_syms::Vector{Symbol}
    label::String
    bind_fn::Any                   # nothing or (p_sym::Dict{Symbol,Float64} -> (τ::Float64 -> Float64))
end

InfectivityKernel(species::Symbol, kernel_fn, param_syms::Vector{Symbol}, label::String) =
    InfectivityKernel(species, kernel_fn, param_syms, label, nothing)

"""
    SusceptibilityKernel

Age-since-recovery continuous waning susceptibility profile `σ_R(a)` declared via
`@susceptibility R(a) = ...` in `@sellke_network` (Forien, Pang, Pardoux & Zotsa-Ngoufack 2025).
"""
struct SusceptibilityKernel
    species::Symbol
    kernel_fn::Any                 # (p_sym::Dict{Symbol,Float64}, a::Float64) -> Float64
    param_syms::Vector{Symbol}
    label::String
    bind_fn::Any                   # nothing or (p_sym::Dict{Symbol,Float64} -> (a::Float64 -> Float64))
end

SusceptibilityKernel(species::Symbol, kernel_fn, param_syms::Vector{Symbol}, label::String) =
    SusceptibilityKernel(species, kernel_fn, param_syms, label, nothing)

"""
    SpeciesSellkeSpec

Per-species Sellke annotations: individual susceptibility multiplier distribution `α_i`,
individual infectivity multiplier distribution `ι_i`, optional age-of-infection
`InfectivityKernel`, and auxiliary counter flag.
"""
struct SpeciesSellkeSpec
    susceptibility::Any            # nothing, UnivariateDistribution, or (Dict{Symbol,Float64} -> UnivariateDistribution)
    infectivity::Any               # nothing, UnivariateDistribution, or (Dict{Symbol,Float64} -> UnivariateDistribution)
    is_counter::Bool
    param_syms::Vector{Symbol}
    infectivity_kernel::Union{Nothing, InfectivityKernel}
end

SpeciesSellkeSpec(; susceptibility = nothing, infectivity = nothing,
                    is_counter::Bool = false, param_syms::Vector{Symbol} = Symbol[],
                    infectivity_kernel::Union{Nothing, InfectivityKernel} = nothing) =
    SpeciesSellkeSpec(susceptibility, infectivity, is_counter, param_syms, infectivity_kernel)

function _eval_dist(spec, p_sym::AbstractDict)::UnivariateDistribution
    d = spec isa UnivariateDistribution ? spec : spec(p_sym)
    d isa UnivariateDistribution ||
        throw(ArgumentError("Sellke distribution specification must evaluate to a Distributions.UnivariateDistribution; got $(typeof(d))."))
    return d
end

function _eval_dist_at(spec, p_sym::AbstractDict, t_enter::Float64, time_dep::Bool)::UnivariateDistribution
    d = if spec isa UnivariateDistribution
        spec
    elseif time_dep
        spec(p_sym, t_enter)
    else
        spec(p_sym)
    end
    d isa UnivariateDistribution ||
        throw(ArgumentError("Sellke distribution specification must evaluate to a Distributions.UnivariateDistribution; got $(typeof(d))."))
    return d
end

function _eval_scalar(fn, p_sym::AbstractDict)
    v = fn isa Number ? fn : fn(p_sym)
    (isfinite(v) && v >= 0) ||
        throw(ArgumentError("Sellke weight/rate must be finite and non-negative; got $v."))
    return v
end

@inline function _primal_val(x::Real)
    if x isa AbstractFloat || x isa Integer || x isa Rational
        return x
    elseif hasproperty(x, :value)
        return _primal_val(getproperty(x, :value))
    elseif hasproperty(x, :val)
        return _primal_val(getproperty(x, :val))
    else
        return x
    end
end

@inline function _primal_f64(x::Real)::Float64
    return Float64(_primal_val(x))
end

"""
    gamma_mean_cv(μ, cv) -> Gamma

Construct a `Distributions.Gamma(shape, scale)` with exact mean `μ > 0` and
coefficient of variation `cv = σ / μ > 0` (`shape = 1 / cv^2`, `scale = μ * cv^2`).
"""
function gamma_mean_cv(μ::Real, cv::Real)
    μp = _primal_val(μ)
    cvp = _primal_val(cv)
    (isfinite(μp) && μp > 0) || throw(DomainError(μ, "gamma_mean_cv requires mean μ > 0."))
    (isfinite(cvp) && cvp > 0) || throw(DomainError(cv, "gamma_mean_cv requires cv > 0."))
    μf = float(μ)
    cvf = float(cv)
    inv_cv = inv(cvf)
    shape = inv_cv * inv_cv
    scale_g = (μf * cvf) * cvf
    return Gamma(shape, scale_g)
end

"""
    gamma_mean_sd(μ, σ) -> Gamma

Construct a `Distributions.Gamma(shape, scale)` with exact mean `μ > 0` and
standard deviation `σ > 0`.
"""
function gamma_mean_sd(μ::Real, σ::Real)
    μp = _primal_val(μ)
    σp = _primal_val(σ)
    (isfinite(μp) && μp > 0) || throw(DomainError(μ, "gamma_mean_sd requires mean μ > 0."))
    (isfinite(σp) && σp > 0) || throw(DomainError(σ, "gamma_mean_sd requires sd σ > 0."))
    T = promote_type(typeof(float(μ)), typeof(float(σ)))
    return gamma_mean_cv(convert(T, μ), _safe_div_ad(convert(T, σ), convert(T, μ)))
end

"""
    weibull_mean_cv(μ, cv) -> Weibull

Construct a `Distributions.Weibull(shape, scale)` with exact mean `μ > 0` and
coefficient of variation `cv = σ / μ > 0`, solving
`log Γ(1 + 2/k) - 2 log Γ(1 + 1/k) = log(1 + cv^2)` for shape `k > 0`.
Supports generic `Real` (including `ForwardDiff.Dual`) via implicit Newton steps.
"""
function weibull_mean_cv(μ::Real, cv::Real)
    μ0 = _primal_f64(μ)
    cv0 = _primal_f64(cv)
    (isfinite(μ0) && μ0 > 0.0) || throw(DomainError(μ, "weibull_mean_cv requires mean μ > 0."))
    (isfinite(cv0) && cv0 > 0.0) || throw(DomainError(cv, "weibull_mean_cv requires cv > 0."))
    k0 = if cv0 < 1e-4
        # 3-term asymptotic inversion of logΓ(1 + 2x) - 2 logΓ(1 + x) = log(1 + cv^2) for x = 1/k
        # achieves ~1e-12 relative accuracy at cv = 1e-4 without loggamma cancellation.
        ζ2 = π * π / 6.0
        ζ3 = 1.2020569031595942
        ζ4 = (π * π) * (π * π) / 90.0
        c1 = ζ3 / ζ2
        c2 = 2.5 * c1 * c1 - 1.75 * ζ4 / ζ2
        # R24-M13: Avoid cv0*cv0 underflow to 0 for tiny cv < 1e-162 via Taylor expansion of sqrt(log1p(cv^2))/sqrt(ζ2)
        x0 = (cv0 / sqrt(ζ2)) * (1.0 - 0.25 * (cv0 * cv0))
        1.0 / (x0 * (1.0 + x0 * (c1 + c2 * x0)))
    else
        target0 = log1p(cv0 * cv0)
        f0(k) = SpecialFunctions.loggamma(1.0 + 2.0 / k) - 2.0 * SpecialFunctions.loggamma(1.0 + 1.0 / k) - target0
        lo = 0.05
        while f0(lo) < 0.0 && lo > 1e-6
            lo *= 0.5
        end
        hi = max(2.0, 2.0 / cv0)
        while f0(hi) > 0.0 && hi < 1e9
            hi *= 2.0
        end
        Roots.find_zero(f0, (lo, hi), Roots.Brent(); xatol = 1e-13, xrtol = 1e-13)
    end
    T = promote_type(typeof(μ), typeof(cv), Float64)
    if T === Float64
        lg0 = SpecialFunctions.loggamma(1.0 + 1.0 / k0)
        λ0 = lg0 > 650.0 ? exp(log(μ0) - lg0) : (μ0 / exp(lg0))
        return Weibull(k0, λ0)
    end
    # Generic Real / Dual path: propagate exact implicit derivative ∂k/∂cv via small-CV series or 2 Newton steps
    μT = convert(T, μ)
    cvT = convert(T, cv)
    kT = convert(T, k0)
    inv_kT = one(T)
    if cv0 < 1e-4
        ζ2 = π * π / 6.0
        ζ3 = 1.2020569031595942
        ζ4 = (π * π) * (π * π) / 90.0
        c1 = ζ3 / ζ2
        c2 = 2.5 * c1 * c1 - 1.75 * ζ4 / ζ2
        x0T = (cvT / sqrt(convert(T, ζ2))) * (one(T) - convert(T, 0.25) * (cvT * cvT))
        # R25-M15: Retain inv_kT directly so scale Dual derivative never suffers from overflowing ∂k/∂cv
        inv_kT = x0T * (one(T) + x0T * (convert(T, c1) + convert(T, c2) * x0T))
        kT = _safe_div_ad(one(T), inv_kT)
    else
        targetT = log1p(cvT * cvT)
        oneT = one(T)
        twoT = convert(T, 2.0)
        if _dual_has_inf(cvT) && !_is_nested_dual(cvT)
            invk0 = 1.0 / k0
            df0 = (2.0 * invk0 * invk0) * (SpecialFunctions.digamma(1.0 + invk0) - SpecialFunctions.digamma(1.0 + 2.0 * invk0))
            slope_k = (2.0 * cv0) / ((1.0 + cv0 * cv0) * df0)
            kT = _scale_partials_safe(k0, cvT, slope_k)
        else
            for _ in 1:2
                invk = oneT / kT
                u1 = oneT + invk
                u2 = oneT + twoT * invk
                fv = SpecialFunctions.loggamma(u2) - twoT * SpecialFunctions.loggamma(u1) - targetT
                df = (twoT * invk * invk) * (SpecialFunctions.digamma(u1) - SpecialFunctions.digamma(u2))
                kT = kT - fv / df
            end
        end
        inv_kT = _safe_div_ad(one(T), kT)
    end
    lgT = SpecialFunctions.loggamma(one(T) + inv_kT)
    λT = _primal_f64(lgT) > 650.0 ? exp(log(μT) - lgT) : (μT / exp(lgT))
    return Weibull(kT, λT)
end

"""
    weibull_mean_sd(μ, σ) -> Weibull

Construct a `Distributions.Weibull(shape, scale)` with exact mean `μ > 0` and
standard deviation `σ > 0` (matching `AlgebraicABMs.jl` `weibullpar(mean, sd)`).
"""
function weibull_mean_sd(μ::Real, σ::Real)
    μ0 = _primal_f64(μ)
    σ0 = _primal_f64(σ)
    (isfinite(μ0) && μ0 > 0.0) || throw(DomainError(μ, "weibull_mean_sd requires mean μ > 0."))
    (isfinite(σ0) && σ0 > 0.0) || throw(DomainError(σ, "weibull_mean_sd requires sd σ > 0."))
    T = promote_type(typeof(float(μ)), typeof(float(σ)))
    μT = convert(T, μ)
    σT = convert(T, σ)
    cvT = _safe_div_ad(σT, μT)
    w = weibull_mean_cv(μT, cvT)
    if _dual_has_inf(cvT) && !_is_nested_dual(μT) && !_is_nested_dual(σT)
        k0 = _primal_f64(Distributions.shape(w))
        cv0 = _primal_f64(cvT)
        invk0 = 1.0 / k0
        lg0 = SpecialFunctions.loggamma(1.0 + invk0)
        λ0 = lg0 > 650.0 ? exp(log(μ0) - lg0) : (μ0 / exp(lg0))
        c_λ = if cv0 < 1e-4
            ζ2 = π * π / 6.0
            ζ3 = 1.2020569031595942
            ζ4 = (π * π) * (π * π) / 90.0
            c1 = ζ3 / ζ2
            c2 = 2.5 * c1 * c1 - 1.75 * ζ4 / ζ2
            x0 = (cv0 / sqrt(ζ2)) * (1.0 - 0.25 * (cv0 * cv0))
            dx0_dcv = (1.0 - 0.75 * cv0 * cv0) / sqrt(ζ2)
            dinvk_dcv = dx0_dcv * (1.0 + x0 * (2.0 * c1 + 3.0 * c2 * x0))
            SpecialFunctions.digamma(1.0 + invk0) * dinvk_dcv
        else
            (cv0 / (1.0 + cv0 * cv0)) * SpecialFunctions.digamma(1.0 + invk0) /
            (SpecialFunctions.digamma(1.0 + 2.0 * invk0) - SpecialFunctions.digamma(1.0 + invk0))
        end
        f_μ = 1.0 + cv0 * c_λ
        f_σ = -c_λ
        λT = convert(T, λ0)
        if f_μ != 0.0
            λT += _scale_partials_log_safe(0.0, f_μ > 0.0 ? μT : -μT, log(abs(f_μ)) - lg0)
        end
        if f_σ != 0.0
            λT += _scale_partials_log_safe(0.0, f_σ > 0.0 ? σT : -σT, log(abs(f_σ)) - lg0)
        end
        return Weibull(Distributions.shape(w), λT)
    end
    return w
end

"""
    lognormal_mean_cv(μ, cv) -> LogNormal

Construct a `Distributions.LogNormal(μ_ln, σ_ln)` with exact mean `μ > 0` and
coefficient of variation `cv = σ / μ > 0`.
"""
function lognormal_mean_cv(μ::Real, cv::Real)
    μp = _primal_val(μ)
    cvp = _primal_val(cv)
    (isfinite(μp) && μp > 0) || throw(DomainError(μ, "lognormal_mean_cv requires mean μ > 0."))
    (isfinite(cvp) && cvp > 0) || throw(DomainError(cv, "lognormal_mean_cv requires cv > 0."))
    T = promote_type(typeof(float(μ)), typeof(float(cv)))
    μf = convert(T, μ)
    cvf = convert(T, cv)
    F = typeof(_primal_val(cvf))
    if cvp > sqrt(floatmax(F)) / 4
        lcv = _safe_log_ad(cvf)
        s2 = 2 * lcv + (2.0 * _primal_f64(lcv) > 40.0 ? zero(T) : log1p(exp(-2 * lcv)))
        σ_ln = sqrt(s2)
        μ_ln = _safe_log_ad(μf) - convert(T, 0.5) * s2
    elseif cvp < sqrt(eps(F))
        c2 = cvf * cvf
        σ_ln = cvf * (one(T) - convert(T, 0.25) * c2)
        μ_ln = _safe_log_ad(μf) - convert(T, 0.5) * c2
    else
        s2 = log1p(cvf * cvf)
        σ_ln = sqrt(s2)
        μ_ln = _safe_log_ad(μf) - convert(T, 0.5) * s2
    end
    return LogNormal(μ_ln, σ_ln)
end

"""
    lognormal_mean_sd(μ, σ) -> LogNormal

Construct a `Distributions.LogNormal(μ_ln, σ_ln)` with exact mean `μ > 0` and
standard deviation `σ > 0`.
"""
function lognormal_mean_sd(μ::Real, σ::Real)
    μp = _primal_val(μ)
    σp = _primal_val(σ)
    (isfinite(μp) && μp > 0) || throw(DomainError(μ, "lognormal_mean_sd requires mean μ > 0."))
    (isfinite(σp) && σp > 0) || throw(DomainError(σ, "lognormal_mean_sd requires sd σ > 0."))
    T = promote_type(typeof(float(μ)), typeof(float(σ)))
    μf = convert(T, μ)
    σf = convert(T, σ)
    cv = _safe_div_ad(σf, μf)
    cvp = _primal_val(cv)
    if isfinite(cvp) && cvp > 0
        return lognormal_mean_cv(μf, cv)
    end
    log_cv = _safe_log_ad(σf) - _safe_log_ad(μf)
    lcv_p = _primal_f64(log_cv)
    if lcv_p > 0.0
        s2 = 2 * log_cv + (2.0 * lcv_p > 40.0 ? zero(T) : log1p(exp(-2 * log_cv)))
        σ_ln = sqrt(s2)
        μ_ln = _safe_log_ad(μf) - convert(T, 0.5) * s2
        return LogNormal(μ_ln, σ_ln)
    end
    throw(DomainError(cv, "lognormal_mean_sd ratio σ/μ underflowed below representable precision."))
end

# ---------------------------------------------------------------------------
# Non-Exponential Initial-Condition Policies (ADR-006 — Milestone 2b)
# ---------------------------------------------------------------------------

"""
    AbstractInitialCondition

Abstract supertype for initial-occupant age/sojourn policies (ADR-006).
"""
abstract type AbstractInitialCondition end

"""
    GrowthAge(r::Real)

Euler–Lotka initial age policy for an exponentially growing outbreak at Malthusian
growth rate `r >= 0`: initial occupant ages follow density `g(a) ∝ exp(-r * a) * S(a)`
where `S(a) = P(D > a)`. `GrowthAge(0.0)` equals `:equilibrium`.
"""
struct GrowthAge <: AbstractInitialCondition
    r::Float64
    function GrowthAge(r::Real)
        rv = Float64(r)
        (isfinite(rv) && rv >= 0.0) ||
            throw(ArgumentError("GrowthAge(r) requires finite r >= 0; got $r."))
        return new(rv)
    end
end

"""
    AgeDensity(source; max_age = Inf)

User-supplied initial age distribution (`UnivariateDistribution` on `[0, ∞)`) or
unnormalized density function `f(a) >= 0` on `[0, max_age]` (ADR-006).
"""
struct AgeDensity{F} <: AbstractInitialCondition
    source::F
    max_age::Float64
    function AgeDensity(source; max_age::Real = Inf)
        ma = Float64(max_age)
        ma > 0.0 || throw(ArgumentError("AgeDensity requires max_age > 0; got $max_age."))
        return new{typeof(source)}(source, ma)
    end
end

"""
    InitialHistory(ages::Dict{Symbol, Vector{Float64}})

Explicit per-occupant initial ages `a_j >= 0` in autonomous compartments (ADR-006).
Impossible ages where `P(D > a_j) == 0` raise a `DomainError`.
"""
struct InitialHistory <: AbstractInitialCondition
    ages::Dict{Symbol, Vector{Float64}}
    function InitialHistory(ages::Dict{Symbol, Vector{Float64}})
        clean = Dict{Symbol, Vector{Float64}}()
        for (k, v) in ages
            fv = Float64.(v)
            all(a -> isfinite(a) && a >= 0.0, fv) ||
                throw(ArgumentError("InitialHistory ages for `$k` must be finite and >= 0."))
            clean[k] = fv
        end
        return new(clean)
    end
end

function validate_initial_history(ic, adapted::AdaptedSystem, u0::AbstractVector{Int})
    validate_initial_condition(ic)
    ic isa InitialHistory || return nothing
    sp_map = Dict(nm => i for (i, nm) in enumerate(adapted.species_names))
    for (k, ages_vec) in ic.ages
        si = get(sp_map, k, nothing)
        si === nothing &&
            throw(ArgumentError("InitialHistory specifies unknown compartment `$k` (available: $(adapted.species_names))."))
        if length(ages_vec) != u0[si]
            throw(ArgumentError("InitialHistory for `$k` provided $(length(ages_vec)) age(s), but u0[$k] = $(u0[si])."))
        end
    end
    return nothing
end

function InitialHistory(pairs::AbstractVector{<:Pair{Symbol, <:AbstractVector{<:Real}}})
    d = Dict{Symbol, Vector{Float64}}()
    for (k, v) in pairs
        fv = Float64.(v)
        all(a -> isfinite(a) && a >= 0.0, fv) ||
            throw(ArgumentError("InitialHistory ages for `$k` must be finite and >= 0."))
        d[k] = fv
    end
    return InitialHistory(d)
end

InitialHistory(p::Pair{Symbol, <:AbstractVector{<:Real}}) = InitialHistory([p])

"""
    validate_initial_condition(ic)

Validate the initial-condition specification (ADR-006).
Supported policies: `:fresh`, `:equilibrium`, `GrowthAge(r)`, `AgeDensity(f)`,
and `InitialHistory(ages)`.
"""
function validate_initial_condition(ic)
    if ic === :fresh || ic === :equilibrium || ic isa AbstractInitialCondition
        return ic
    end
    throw(ArgumentError("Unsupported initial condition `$ic`; expected `:fresh`, `:equilibrium`, `GrowthAge(r)`, `AgeDensity(f)`, or `InitialHistory(ages)`."))
end

# ---------------------------------------------------------------------------
# Moment-and-routing-matched Markovian surrogates (ADR-001)
# ---------------------------------------------------------------------------

function _normalize_weights_safe(w::AbstractVector{<:Real})::Vector{Float64}
    wf = Float64.(w)
    max_w = 0.0
    @inbounds for x in wf
        (isfinite(x) && x >= 0.0) || throw(ArgumentError("Weights must be finite and non-negative; got $x."))
        x > max_w && (max_w = x)
    end
    max_w > 0.0 || throw(ArgumentError("Weights must have strictly positive sum."))
    scaled = Vector{Float64}(undef, length(wf))
    s = 0.0
    @inbounds for i in eachindex(wf)
        si = wf[i] / max_w
        scaled[i] = si
        s += si
    end
    @inbounds for i in eachindex(scaled)
        scaled[i] /= s
    end
    return scaled
end

"""
    surrogate_rates_branching(weights, dists) -> (rates, probs, mean_sojourn)

Compute the exact moment-and-routing-matched Markovian surrogate rates for
`BranchingSojourn` (ADR-001):
`q_k = p_k / ∑_j p_j E[D_j]`.
Preserves exact next-generation `R_0` and deterministic final size.
"""
function surrogate_rates_branching(weights::AbstractVector{<:Real},
                                   dists::AbstractVector{<:UnivariateDistribution})
    length(weights) == length(dists) || throw(ArgumentError("weights and dists length mismatch."))
    probs = _normalize_weights_safe(weights)
    mean_sojourn = 0.0
    for k in eachindex(probs)
        probs[k] > 0.0 || continue
        mean_sojourn += probs[k] * _dist_mean_safe(dists[k])
    end
    mean_sojourn > 0.0 || throw(ArgumentError("Mean sojourn time must be strictly positive."))
    rates = probs ./ mean_sojourn
    return (rates = rates, probs = probs, mean_sojourn = mean_sojourn)
end

# Self-contained 32-point Gauss-Legendre nodes/weights on [0, 1] (zero extra deps)
function _gl_nodes_weights(n::Int)
    nodes = Vector{Float64}(undef, n)
    weights = Vector{Float64}(undef, n)
    m = div(n + 1, 2)
    for i in 1:m
        z = cos(pi * (i - 0.25) / (n + 0.5))
        dp = 0.0
        for _ in 1:50
            p1 = 1.0
            p2 = 0.0
            for j in 1:n
                p3 = p2
                p2 = p1
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j
            end
            dp = n * (z * p1 - p2) / (z * z - 1.0)
            z_new = z - p1 / dp
            if abs(z_new - z) <= 1e-15
                z = z_new
                break
            end
            z = z_new
        end
        w = 2.0 / ((1.0 - z * z) * dp * dp)
        nodes[i] = 0.5 * (1.0 - z)
        nodes[n + 1 - i] = 0.5 * (1.0 + z)
        weights[i] = 0.5 * w
        weights[n + 1 - i] = 0.5 * w
    end
    return nodes, weights
end

const _GL32_NODES, _GL32_WEIGHTS = _gl_nodes_weights(32)

function _quad_01(f::Function, n_panels::Int = 8)::Float64
    h = 1.0 / n_panels
    acc = 0.0
    for p in 0:(n_panels - 1)
        a = p * h
        @inbounds for i in eachindex(_GL32_NODES)
            x = a + h * _GL32_NODES[i]
            acc += _GL32_WEIGHTS[i] * f(x)
        end
    end
    return acc * h
end

@inline _bound_lo(x)::Float64 = x === nothing ? -Inf : Float64(_primal_f64(x))
@inline _bound_hi(x)::Float64 = x === nothing ? Inf : Float64(_primal_f64(x))

@inline function _dist_partype(d::UnivariateDistribution)
    if d isa Dirac
        return typeof(float(d.value))
    elseif d isa Distributions.DiscreteNonParametric
        return promote_type(float(eltype(Distributions.support(d))), float(eltype(Distributions.probs(d))))
    elseif d isa Distributions.LocationScale
        return promote_type(typeof(float(d.μ)), typeof(float(d.σ)), _dist_partype(d.ρ))
    elseif d isa Distributions.Truncated
        T = _dist_partype(d.untruncated)
        d.lower !== nothing && (T = promote_type(T, typeof(float(d.lower))))
        d.upper !== nothing && (T = promote_type(T, typeof(float(d.upper))))
        return T
    elseif d isa Distributions.Censored
        T = _dist_partype(d.uncensored)
        d.lower !== nothing && (T = promote_type(T, typeof(float(d.lower))))
        d.upper !== nothing && (T = promote_type(T, typeof(float(d.upper))))
        return T
    elseif d isa Distributions.MixtureModel
        T = float(eltype(Distributions.probs(d)))
        for c in Distributions.components(d)
            T = promote_type(T, _dist_partype(c))
        end
        return T
    end
    return float(Distributions.partype(d))
end

@inline function _is_integer_lattice_dist(d::UnivariateDistribution)::Bool
    if d isa Dirac
        v = Float64(_primal_f64(d.value))
        return isfinite(v) && isinteger(v) && abs(v) < 4.503599627370496e15
    elseif d isa Distributions.DiscreteNonParametric || d isa Distributions.LocationScale
        return false
    elseif d isa Distributions.Censored
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        return _is_integer_lattice_dist(d.uncensored) &&
               (!isfinite(lo) || isinteger(lo)) && (!isfinite(hi) || isinteger(hi))
    elseif d isa Distributions.Truncated
        return _is_integer_lattice_dist(d.untruncated)
    elseif d isa Distributions.MixtureModel
        return all(_is_integer_lattice_dist, Distributions.components(d))
    elseif d isa DiscreteUnivariateDistribution
        return true
    end
    return false
end

function _affine_inv_snap(t::Float64, μ_ls::Float64, σ_ls::Float64, ρ::UnivariateDistribution,
                          tol::Float64 = 0.0)::Float64
    u = (t - μ_ls) / σ_ls
    (isfinite(t) && isfinite(u) && _dist_has_atoms(ρ)) || return u
    @inline function _match_or_order(a::Float64)::Tuple{Bool, Float64}
        isfinite(a) || return (false, u)
        y_a = μ_ls + σ_ls * a
        if tol > 0.0
            abs(y_a - t) <= tol && return (true, a)
            return (false, u)
        end
        if y_a == t
            return (true, a)
        elseif abs(u - a) <= 16.0 * eps(max(1.0, abs(u), abs(a)))
            # Division rounded onto or just past atom `a` even though exact forward image `μ + σ*a != t`:
            # enforce strict ordering of `u` vs `a` matching exact forward ordering of `t` vs `y_a`.
            if σ_ls > 0.0
                if y_a > t && u >= a
                    return (true, prevfloat(a))
                elseif y_a < t && u <= a
                    return (true, nextfloat(a))
                end
            else
                if y_a > t && u <= a
                    return (true, nextfloat(a))
                elseif y_a < t && u >= a
                    return (true, prevfloat(a))
                end
            end
        end
        return (false, u)
    end
    if _is_integer_lattice_dist(ρ)
        kr = round(u)
        if isfinite(kr)
            # Check nearest integer lattice points for exact forward-image equality or strict ordering
            for dk in (0.0, -1.0, 1.0)
                k_try = kr + dk
                isfinite(k_try) || continue
                y_k = μ_ls + σ_ls * k_try
                if (tol > 0.0 ? abs(y_k - t) <= tol : y_k == t)
                    return k_try
                end
            end
            if tol == 0.0
                # Ensure `u` lies on the exact side of `kr` matching `t` vs `μ_ls + σ_ls * kr`
                y_k = μ_ls + σ_ls * kr
                if σ_ls > 0.0
                    if y_k > t && u >= kr
                        return prevfloat(kr)
                    elseif y_k < t && u <= kr
                        return nextfloat(kr)
                    end
                else
                    if y_k > t && u <= kr
                        return nextfloat(kr)
                    elseif y_k < t && u >= kr
                        return prevfloat(kr)
                    end
                end
            end
        end
        return u
    elseif ρ isa Dirac
        matched, u_out = _match_or_order(Float64(_primal_f64(ρ.value)))
        return matched ? u_out : u
    elseif ρ isa LogNormal && Float64(_primal_f64(ρ.σ)) == 0.0
        matched, u_out = _match_or_order(exp(Float64(_primal_f64(ρ.μ))))
        return matched ? u_out : u
    elseif ρ isa Distributions.DiscreteNonParametric
        for xv in Distributions.support(ρ)
            xvf = Float64(_primal_f64(xv))
            matched, u_out = _match_or_order(xvf)
            matched && return u_out
        end
        return u
    elseif ρ isa Distributions.Censored
        lo_c = _bound_lo(ρ.lower)
        hi_c = _bound_hi(ρ.upper)
        if isfinite(lo_c)
            matched, u_out = _match_or_order(lo_c)
            matched && return u_out
        end
        if isfinite(hi_c)
            matched, u_out = _match_or_order(hi_c)
            matched && return u_out
        end
        return _affine_inv_snap(t, μ_ls, σ_ls, ρ.uncensored, tol)
    elseif ρ isa Distributions.Truncated
        return _affine_inv_snap(t, μ_ls, σ_ls, ρ.untruncated, tol)
    elseif ρ isa Distributions.LocationScale
        μ2 = Float64(_primal_f64(ρ.μ)); σ2 = Float64(_primal_f64(ρ.σ))
        if σ2 == 0.0
            matched, u_out = _match_or_order(μ2)
            return matched ? u_out : u
        end
        z_snap = _affine_inv_snap(t, μ_ls + σ_ls * μ2, σ_ls * σ2, ρ.ρ, tol)
        return μ2 + σ2 * z_snap
    elseif ρ isa Distributions.MixtureModel
        for c in Distributions.components(ρ)
            u_c = _affine_inv_snap(t, μ_ls, σ_ls, c, tol)
            if u_c != u
                return u_c
            end
        end
        return u
    end
    return u
end

function _snap_atom_t(d::UnivariateDistribution, t::Float64, tol::Float64)::Float64
    isfinite(t) || return t
    if d isa Dirac
        v = Float64(d.value)
        return (isfinite(v) && abs(v - t) <= tol) ? v : t
    elseif d isa LogNormal && Float64(d.σ) == 0.0
        v = exp(Float64(d.μ))
        return (isfinite(v) && abs(v - t) <= tol) ? v : t
    elseif d isa Distributions.DiscreteNonParametric
        for xv in Distributions.support(d)
            xvf = Float64(xv)
            if isfinite(xvf) && abs(xvf - t) <= tol
                return xvf
            end
        end
        return t
    elseif d isa Distributions.Censored
        lo_c = _bound_lo(d.lower)
        hi_c = _bound_hi(d.upper)
        if isfinite(lo_c) && abs(lo_c - t) <= tol
            return lo_c
        elseif isfinite(hi_c) && abs(hi_c - t) <= tol
            return hi_c
        end
        return _snap_atom_t(d.uncensored, t, tol)
    elseif d isa Distributions.Truncated
        return _snap_atom_t(d.untruncated, t, tol)
    elseif d isa Distributions.LocationScale
        μ_ls = Float64(d.μ); σ_ls = Float64(d.σ)
        if σ_ls == 0.0
            return abs(μ_ls - t) <= tol ? μ_ls : t
        end
        u_snap = _affine_inv_snap(t, μ_ls, σ_ls, d.ρ, tol)
        y_snap = μ_ls + σ_ls * u_snap
        if isfinite(y_snap) && abs(y_snap - t) <= tol && _atom_prob_comp(d.ρ, u_snap) > 0.0
            return y_snap
        end
        return t
    elseif d isa Distributions.MixtureModel
        for c in Distributions.components(d)
            tc = _snap_atom_t(c, t, tol)
            if tc != t && _atom_prob_comp(d, tc) > 0.0
                return tc
            end
        end
        return t
    elseif d isa DiscreteUnivariateDistribution
        kr = round(t)
        return (abs(kr - t) <= tol && _atom_prob_comp(d, kr) > 0.0) ? kr : t
    end
    return t
end

@inline function _trunc_total_mass(d::Distributions.Truncated)::Float64
    u = d.untruncated
    if !_dist_has_atoms(u)
        return Float64(d.tp)
    end
    lo = _bound_lo(d.lower)
    hi = _bound_hi(d.upper)
    s_lo = isfinite(lo) ? _surv_inclusive_comp(u, lo) : 1.0
    s_hi = isfinite(hi) ? _safe_ccdf(u, hi) : 0.0
    if s_lo >= 0.5 && s_hi >= 0.5 && isfinite(hi)
        c_hi = _safe_cdf(u, hi)
        lc_lo = isfinite(lo) ? _safe_logcdf_strict(u, lo) : -Inf
        c_lo = isfinite(lc_lo) ? exp(lc_lo) : 0.0
        return clamp(c_hi - c_lo, 0.0, 1.0)
    end
    return clamp(s_lo - s_hi, 0.0, 1.0)
end

@inline function _safe_logcdf(d::UnivariateDistribution, t::Float64)::Float64
    if d isa Dirac
        return t >= Float64(d.value) ? 0.0 : -Inf
    elseif d isa LogNormal && Float64(d.σ) == 0.0
        v = exp(Float64(d.μ))
        return isinf(v) ? ((isinf(t) && t > 0.0) ? 0.0 : -Inf) : (t >= v ? 0.0 : -Inf)
    elseif d isa Weibull
        t <= 0.0 && return -Inf
        isinf(t) && return 0.0
        u = Float64(Distributions.shape(d)) * _log_ratio_near(t, Float64(Distributions.scale(d)))
        u < -37.0 && return u
        lc = -exp(u)
        isfinite(lc) || return 0.0
        return lc < -0.6931471805599453 ? log1p(-exp(lc)) : log(-expm1(lc))
    elseif d isa Distributions.Censored
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        t < lo && return -Inf
        t >= hi && return 0.0
        return _safe_logcdf(d.uncensored, t)
    elseif d isa Distributions.LocationScale
        μ_ls = Float64(d.μ)
        σ_ls = Float64(d.σ)
        if σ_ls > 0.0
            return _safe_logcdf(d.ρ, _affine_inv_snap(t, μ_ls, σ_ls, d.ρ))
        elseif σ_ls < 0.0
            return _safe_logsurv_inclusive(d.ρ, _affine_inv_snap(t, μ_ls, σ_ls, d.ρ))
        else
            return t >= μ_ls ? 0.0 : -Inf
        end
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        acc = 0.0
        @inbounds for i in eachindex(xs)
            if Float64(xs[i]) <= t
                acc += Float64(ps[i])
            end
        end
        return acc > 0.0 ? min(0.0, log(acc)) : -Inf
    elseif d isa Distributions.MixtureModel
        ps = Distributions.probs(d)
        cs = Distributions.components(d)
        m = -Inf
        lws = Vector{Float64}(undef, length(cs))
        @inbounds for i in eachindex(cs)
            pi = Float64(ps[i])
            lw = pi > 0.0 ? (log(pi) + _safe_logcdf(cs[i], t)) : -Inf
            lws[i] = lw
            lw > m && (m = lw)
        end
        isfinite(m) || return -Inf
        acc = 0.0
        @inbounds for lw in lws
            isfinite(lw) && (acc += exp(lw - m))
        end
        return min(0.0, m + log(acc))
    elseif d isa Distributions.Truncated
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        t < lo && return -Inf
        t >= hi && return 0.0
        lc_s = _safe_logcdf_strict(d, t)
        lp_a = _dist_has_atoms(d.untruncated) ? _log_atom_prob_comp(d, t) : -Inf
        return isfinite(lp_a) ? min(0.0, _log_add_exp_f64(lc_s, lp_a)) : lc_s
    elseif d isa Poisson
        t < 0.0 && return -Inf
        isinf(t) && return 0.0
        k_int = floor(t)
        λ_p = Float64(Distributions.rate(d))
        if k_int > 50.0 && isfinite(k_int) && λ_p > 0.0
            return _safe_logccdf(Gamma(k_int + 1.0, 1.0), λ_p)
        end
        return Float64(Distributions.logcdf(d, k_int))
    end
    lc = try Float64(Distributions.logcdf(d, t)) catch; -Inf end
    if !isfinite(lc)
        c0 = _safe_cdf(d, t)
        lc = c0 > 0.0 ? min(0.0, log(c0)) : -Inf
    end
    return lc
end

@inline function _safe_logcdf_strict(d::UnivariateDistribution, t::Float64)::Float64
    if d isa Dirac
        return t > Float64(d.value) ? 0.0 : -Inf
    elseif d isa LogNormal && Float64(d.σ) == 0.0
        v = exp(Float64(d.μ))
        return isinf(v) ? -Inf : (t > v ? 0.0 : -Inf)
    elseif d isa Distributions.Censored
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        t <= lo && return -Inf
        t > hi && return 0.0
        return _safe_logcdf_strict(d.uncensored, t)
    elseif d isa Distributions.Truncated
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        t <= lo && return -Inf
        t > hi && return 0.0
        u = d.untruncated
        tp = _trunc_total_mass(d)
        logZ = if tp > 1e-200
            log(tp)
        else
            ls_lo_z = isfinite(lo) ? _safe_logsurv_inclusive(u, lo) : 0.0
            ls_hi_z = isfinite(hi) ? _safe_logccdf(u, hi) : -Inf
            if isfinite(ls_lo_z) && ls_lo_z < -0.5 && (!isfinite(ls_hi_z) || ls_hi_z < ls_lo_z)
                isfinite(ls_hi_z) ? (ls_lo_z + log(-expm1(ls_hi_z - ls_lo_z))) : ls_lo_z
            else
                lc_hi_z = isfinite(hi) ? _safe_logcdf(u, hi) : 0.0
                lc_lo_z = isfinite(lo) ? _safe_logcdf_strict(u, lo) : -Inf
                if isfinite(lc_hi_z) && (!isfinite(lc_lo_z) || lc_lo_z < lc_hi_z)
                    isfinite(lc_lo_z) ? (lc_hi_z + log(-expm1(lc_lo_z - lc_hi_z))) : lc_hi_z
                else
                    -Inf
                end
            end
        end
        isfinite(logZ) || return -Inf
        lc_t = _safe_logcdf_strict(u, t)
        if lc_t <= -0.5
            isfinite(lc_t) || return -Inf
            lc_lo = isfinite(lo) ? _safe_logcdf_strict(u, lo) : -Inf
            !isfinite(lc_lo) && return min(0.0, lc_t - logZ)
            lc_lo >= lc_t && return -Inf
            return min(0.0, lc_t + log(-expm1(lc_lo - lc_t)) - logZ)
        else
            ls_lo = isfinite(lo) ? _safe_logsurv_inclusive(u, lo) : 0.0
            isfinite(ls_lo) || return -Inf
            ls_t = _safe_logsurv_inclusive(u, t)
            !isfinite(ls_t) && return min(0.0, ls_lo - logZ)
            ls_t >= ls_lo && return -Inf
            return min(0.0, ls_lo + log(-expm1(ls_t - ls_lo)) - logZ)
        end
    elseif d isa Distributions.LocationScale
        μ_ls = Float64(d.μ)
        σ_ls = Float64(d.σ)
        if σ_ls > 0.0
            return _safe_logcdf_strict(d.ρ, _affine_inv_snap(t, μ_ls, σ_ls, d.ρ))
        elseif σ_ls < 0.0
            return _safe_logccdf(d.ρ, _affine_inv_snap(t, μ_ls, σ_ls, d.ρ))
        else
            return t > μ_ls ? 0.0 : -Inf
        end
    elseif d isa Distributions.MixtureModel
        ps = Distributions.probs(d)
        cs = Distributions.components(d)
        m = -Inf
        lws = Vector{Float64}(undef, length(cs))
        @inbounds for i in eachindex(cs)
            pi = Float64(ps[i])
            lw = pi > 0.0 ? (log(pi) + _safe_logcdf_strict(cs[i], t)) : -Inf
            lws[i] = lw
            lw > m && (m = lw)
        end
        isfinite(m) || return -Inf
        acc = 0.0
        @inbounds for lw in lws
            isfinite(lw) && (acc += exp(lw - m))
        end
        return min(0.0, m + log(acc))
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        acc = 0.0
        @inbounds for i in eachindex(xs)
            if Float64(xs[i]) < t
                acc += Float64(ps[i])
            end
        end
        return acc > 0.0 ? log(clamp(acc, 0.0, 1.0)) : -Inf
    elseif d isa Poisson
        t <= 0.0 && return -Inf
        isinf(t) && return 0.0
        k_prev = isinteger(t) ? (t - 1.0) : floor(t)
        k_prev < 0.0 && return -Inf
        λ_p = Float64(Distributions.rate(d))
        if k_prev > 50.0 && isfinite(k_prev) && λ_p > 0.0
            return _safe_logccdf(Gamma(k_prev + 1.0, 1.0), λ_p)
        end
        return Float64(Distributions.logcdf(d, k_prev))
    elseif d isa DiscreteUnivariateDistribution && !(d isa Distributions.Truncated)
        k_prev = isinteger(t) ? (t - 1.0) : floor(t)
        return Float64(Distributions.logcdf(d, k_prev))
    elseif d isa Weibull
        t <= 0.0 && return -Inf
        isinf(t) && return 0.0
        u = Float64(Distributions.shape(d)) * _log_ratio_near(t, Float64(Distributions.scale(d)))
        u < -37.0 && return u
        lc = -exp(u)
        isfinite(lc) || return 0.0
        return lc < -0.6931471805599453 ? log1p(-exp(lc)) : log(-expm1(lc))
    elseif !_dist_has_atoms(d)
        return Float64(Distributions.logcdf(d, t))
    else
        p = clamp(Float64(Distributions.cdf(d, t)) - _atom_prob_comp(d, t), 0.0, 1.0)
        return p > 0.0 ? log(p) : -Inf
    end
end

@inline function _log_add_exp_f64(a::Float64, b::Float64)::Float64
    if isfinite(a) && isfinite(b)
        m = max(a, b)
        return m + log1p(exp(min(a, b) - m))
    elseif isfinite(a)
        return a
    else
        return b
    end
end

function _log_atom_prob_comp(d::UnivariateDistribution, t::Float64)::Float64
    if d isa Dirac
        return t == Float64(d.value) ? 0.0 : -Inf
    elseif d isa LogNormal && Float64(d.σ) == 0.0
        return t == exp(Float64(d.μ)) ? 0.0 : -Inf
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        acc = 0.0
        @inbounds for i in eachindex(xs)
            if Float64(xs[i]) == t
                pi = Float64(ps[i])
                pi > 0.0 && (acc += pi)
            end
        end
        return acc > 0.0 ? min(0.0, log(acc)) : -Inf
    elseif d isa Distributions.Censored
        lo_c = _bound_lo(d.lower)
        hi_c = _bound_hi(d.upper)
        (t < lo_c || t > hi_c) && return -Inf
        lp = -Inf
        if isfinite(lo_c) && t == lo_c
            lc_lo = _safe_logcdf(d.uncensored, lo_c)
            lp = _log_add_exp_f64(lp, lc_lo)
        end
        if isfinite(hi_c) && t == hi_c
            lc_hi = hi_c > lo_c ? _safe_logsurv_inclusive(d.uncensored, hi_c) : _safe_logccdf(d.uncensored, hi_c)
            lp = _log_add_exp_f64(lp, lc_hi)
        end
        if t > lo_c && t < hi_c && _dist_has_atoms(d.uncensored)
            lp = _log_add_exp_f64(lp, _log_atom_prob_comp(d.uncensored, t))
        end
        return isfinite(lp) ? min(0.0, lp) : -Inf
    elseif d isa Distributions.MixtureModel
        ps = Distributions.probs(d)
        cs = Distributions.components(d)
        lp = -Inf
        @inbounds for i in eachindex(cs)
            pi = Float64(ps[i])
            if pi > 0.0
                lci = _log_atom_prob_comp(cs[i], t)
                isfinite(lci) && (lp = _log_add_exp_f64(lp, log(pi) + lci))
            end
        end
        return isfinite(lp) ? min(0.0, lp) : -Inf
    elseif d isa Distributions.Truncated
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        (t >= lo && t <= hi) || return -Inf
        tp = _trunc_total_mass(d)
        if tp <= 1e-12
            ok_bd, k_lo_bd, k_hi_bd = _bounded_discrete_trunc_bounds(d)
            if ok_bd
                (isfinite(t) && isinteger(t)) || return -Inf
                kt = Int(t)
                (k_lo_bd <= kt <= k_hi_bd) || return -Inf
                du = d.untruncated
                lp_t = Float64(Distributions.logpdf(du, kt))
                isfinite(lp_t) || return -Inf
                m_all = -Inf
                for k in k_lo_bd:k_hi_bd
                    lpk = Float64(Distributions.logpdf(du, k))
                    lpk > m_all && (m_all = lpk)
                end
                isfinite(m_all) || return -Inf
                z_all = 0.0
                for k in k_lo_bd:k_hi_bd
                    lpk = Float64(Distributions.logpdf(du, k))
                    isfinite(lpk) && (z_all += exp(lpk - m_all))
                end
                return z_all > 0.0 ? min(0.0, lp_t - (m_all + log(z_all))) : -Inf
            end
        end
        lp_u = _log_atom_prob_comp(d.untruncated, t)
        isfinite(lp_u) || return -Inf
        if tp > 1e-200
            return min(0.0, lp_u - log(tp))
        end
        lc_lo = isfinite(lo) ? _safe_logsurv_inclusive(d.untruncated, lo) : 0.0
        lc_hi = isfinite(hi) ? _safe_logccdf(d.untruncated, hi) : -Inf
        l_tp = if isfinite(lc_lo) && (!isfinite(lc_hi) || lc_hi < lc_lo)
            isfinite(lc_hi) ? (lc_lo + log(-expm1(lc_hi - lc_lo))) : lc_lo
        elseif isfinite(hi)
            lf_hi = _safe_logcdf(d.untruncated, hi)
            lf_lo = isfinite(lo) ? _safe_logcdf_strict(d.untruncated, lo) : -Inf
            isfinite(lf_hi) ? ((isfinite(lf_lo) && lf_lo < lf_hi) ? (lf_hi + log(-expm1(lf_lo - lf_hi))) : lf_hi) : -Inf
        else
            -Inf
        end
        return isfinite(l_tp) ? min(0.0, lp_u - l_tp) : -Inf
    elseif d isa Distributions.LocationScale
        μ_ls = Float64(d.μ)
        σ_ls = Float64(d.σ)
        if σ_ls == 0.0
            return t == μ_ls ? 0.0 : -Inf
        end
        _dist_has_atoms(d.ρ) || return -Inf
        u = _affine_inv_snap(t, μ_ls, σ_ls, d.ρ)
        lp = _log_atom_prob_comp(d.ρ, u)
        isfinite(lp) && return lp
        if d.ρ isa Distributions.DiscreteNonParametric
            xs = Distributions.support(d.ρ)
            ps = Distributions.probs(d.ρ)
            acc = 0.0
            @inbounds for i in eachindex(xs)
                if μ_ls + σ_ls * Float64(xs[i]) == t
                    pi = Float64(ps[i])
                    pi > 0.0 && (acc += pi)
                end
            end
            return acc > 0.0 ? min(0.0, log(acc)) : -Inf
        end
        return -Inf
    elseif d isa DiscreteUnivariateDistribution
        isfinite(t) && isinteger(t) || return -Inf
        lp = if abs(t) < Float64(typemax(Int) - 1024)
            try Float64(Distributions.logpdf(d, Int(t))) catch; -Inf end
        else
            try Float64(Distributions.logpdf(d, t)) catch; -Inf end
        end
        return (isfinite(lp) && lp <= 0.0) ? lp : (lp > 0.0 && isfinite(lp) ? 0.0 : -Inf)
    end
    return -Inf
end

@inline function _safe_logsurv_inclusive(d::UnivariateDistribution, t::Float64)::Float64
    lc = _safe_logccdf(d, t)
    lp = _dist_has_atoms(d) ? _log_atom_prob_comp(d, t) : -Inf
    if isfinite(lp)
        return min(0.0, _log_add_exp_f64(lc, lp))
    end
    return lc
end

@inline function _safe_log_ad(x::T) where {T <: Real}
    xp = _primal_f64(x)
    if x isa AbstractFloat || (1e-150 < xp < 1e150) || !(xp > 0.0) || !isfinite(xp)
        return log(x)
    end
    _, e = frexp(xp)
    sh = clamp(-e, -1020, 1020)
    xs = x * ldexp(1.0, sh)
    return log(xs) - convert(T, Float64(sh) * log(2.0))
end

@inline function _dual_max_abs_partial(x)::Float64
    x isa Union{AbstractFloat, Integer} && return 0.0
    m = 0.0
    if hasproperty(x, :partials)
        for p in x.partials
            pm = max(abs(_primal_f64(p)), _dual_max_abs_partial(p))
            isnan(pm) && return Inf
            pm > m && (m = pm)
        end
    elseif hasproperty(x, :der)
        p = getproperty(x, :der)
        pm = max(abs(_primal_f64(p)), _dual_max_abs_partial(p))
        isnan(pm) && return Inf
        pm > m && (m = pm)
    end
    if hasproperty(x, :value)
        vm = _dual_max_abs_partial(getproperty(x, :value))
        isnan(vm) && return Inf
        vm > m && (m = vm)
    elseif hasproperty(x, :val)
        vm = _dual_max_abs_partial(getproperty(x, :val))
        isnan(vm) && return Inf
        vm > m && (m = vm)
    end
    return m
end

@inline function _dual_has_nan(x)::Bool
    if x isa Union{AbstractFloat, Integer}
        return isnan(x)
    end
    isnan(_primal_val(x)) && return true
    if hasproperty(x, :partials)
        for p in x.partials
            _dual_has_nan(p) && return true
        end
    end
    if hasproperty(x, :der) && _dual_has_nan(getproperty(x, :der))
        return true
    end
    if hasproperty(x, :value) && _dual_has_nan(getproperty(x, :value))
        return true
    elseif hasproperty(x, :val) && _dual_has_nan(getproperty(x, :val))
        return true
    end
    return false
end

@inline function _safe_div_ad(a::T, b::T) where {T <: Real}
    bp = _primal_f64(b)
    if (a isa AbstractFloat && b isa AbstractFloat) || (1e-150 < abs(bp) < 1e150) || bp == 0.0 || !isfinite(bp)
        return a / b
    end
    ap = _primal_f64(a)
    q = ap / bp
    isinf(q) && return convert(T, q)
    num = q == 0.0 ? a : (a - convert(T, q) * b)
    _, e = frexp(bp)
    s_lin = ldexp(1.0, clamp(-e, -1020, 1020))
    b_sl = b * s_lin
    nested = _is_nested_dual(a) || _is_nested_dual(b)
    if nested
        if !_dual_has_inf(b_sl) && abs(bp * s_lin) >= 1e-150 && abs(bp * s_lin) <= 1e150
            q_sl = convert(T, q) + (num * s_lin) / b_sl
            _dual_has_nan(q_sl) || return q_sl
        end
        s_n = ldexp(1.0, clamp(-e, -500, 500))
        b_sn = b * s_n
        if !_dual_has_inf(b_sn) && abs(bp * s_n) >= 1e-150 && abs(bp * s_n) <= 1e150
            q_sn = convert(T, q) + (num * s_n) / b_sn
            _dual_has_nan(q_sn) || return q_sn
        end
        return convert(T, q) + (num * s_lin) / (bp * s_lin)
    end
    if _dual_has_inf(b_sl)
        return convert(T, q) + (num * s_lin) / (bp * s_lin)
    end
    return convert(T, q) + (num * s_lin) / b_sl
end

# R27-M10 / R27-M11: Shared near-unity log-ratio helper preserving adjacent-ULP discrimination
@inline function _log_ratio_near(x::T, ref::T) where {T <: Real}
    xp = _primal_f64(x)
    rp = _primal_f64(ref)
    if isfinite(xp) && isfinite(rp) && rp > 0.0 && 0.5 * rp <= xp <= 2.0 * rp
        return log1p(_safe_div_ad(x - ref, ref))
    end
    return _safe_log_ad(x) - _safe_log_ad(ref)
end

@inline function _safe_ccdf(d::UnivariateDistribution, t::Float64)::Float64
    if d isa Dirac
        return t < Float64(d.value) ? 1.0 : 0.0
    elseif d isa LogNormal && Float64(d.σ) == 0.0
        v = exp(Float64(d.μ))
        return isinf(v) ? ((isinf(t) && t > 0.0) ? 0.0 : 1.0) : (t < v ? 1.0 : 0.0)
    elseif d isa Weibull
        t <= 0.0 && return 1.0
        isinf(t) && return 0.0
        return clamp(exp(_safe_logccdf(d, t)), 0.0, 1.0)
    elseif d isa Gamma || d isa Erlang
        t <= 0.0 && return 1.0
        isinf(t) && return 0.0
        k = Float64(Distributions.shape(d))
        θ = Float64(Distributions.scale(d))
        if t / θ == 0.0
            lp = k * (log(t) - log(θ)) - SpecialFunctions.loggamma(k + 1.0)
            return lp < -745.1332191019412 ? 1.0 : clamp(-expm1(lp), 0.0, 1.0)
        end
        return Float64(Distributions.ccdf(d, t))
    elseif d isa Distributions.MixtureModel
        ps = Distributions.probs(d)
        cs = Distributions.components(d)
        acc = 0.0
        @inbounds for i in eachindex(cs)
            pi = Float64(ps[i])
            pi > 0.0 && (acc += pi * _safe_ccdf(cs[i], t))
        end
        return clamp(acc, 0.0, 1.0)
    elseif d isa Distributions.Censored
        t < _bound_lo(d.lower) && return 1.0
        t >= _bound_hi(d.upper) && return 0.0
        return _safe_ccdf(d.uncensored, t)
    elseif d isa Distributions.Truncated
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        t < lo && return 1.0
        t >= hi && return 0.0
        tp = _trunc_total_mass(d)
        s_hi = isfinite(hi) ? _safe_ccdf(d.untruncated, hi) : 0.0
        if tp <= 1e-12 || s_hi >= 0.5
            lc = _safe_logccdf(d, t)
            return isfinite(lc) ? clamp(exp(lc), 0.0, 1.0) : 0.0
        end
        s_t = _safe_ccdf(d.untruncated, t)
        return clamp((s_t - s_hi) / tp, 0.0, 1.0)
    elseif d isa Distributions.LocationScale
        μ_ls = Float64(d.μ)
        σ_ls = Float64(d.σ)
        if σ_ls > 0.0
            return _safe_ccdf(d.ρ, _affine_inv_snap(t, μ_ls, σ_ls, d.ρ))
        elseif σ_ls < 0.0
            u = _affine_inv_snap(t, μ_ls, σ_ls, d.ρ)
            # P(μ + σX > t) = P(X < u) evaluated directly without 1 - S cancellation
            lc = _safe_logcdf_strict(d.ρ, u)
            return isfinite(lc) ? clamp(exp(lc), 0.0, 1.0) : 0.0
        else
            return t < μ_ls ? 1.0 : 0.0
        end
    elseif d isa DiscreteUnivariateDistribution && !(d isa Distributions.DiscreteNonParametric)
        if t >= Float64(typemax(Int) - 1024)
            if d isa Geometric
                p = Float64(Distributions.succprob(d))
                return p <= 0.0 ? 1.0 : (p >= 1.0 ? 0.0 : exp((floor(t) + 1.0) * log1p(-p)))
            end
            return try Float64(Distributions.ccdf(d, t)) catch; 0.0 end
        end
    end
    return Float64(Distributions.ccdf(d, t))
end

@inline function _safe_cdf(d::UnivariateDistribution, t::Float64)::Float64
    if d isa LogNormal && Float64(d.σ) == 0.0
        v = exp(Float64(d.μ))
        return isinf(v) ? ((isinf(t) && t > 0.0) ? 1.0 : 0.0) : (t >= v ? 1.0 : 0.0)
    elseif d isa Weibull
        t <= 0.0 && return 0.0
        isinf(t) && return 1.0
        lc = _safe_logccdf(d, t)
        isfinite(lc) || return 1.0
        return clamp(-expm1(lc), 0.0, 1.0)
    elseif d isa Gamma || d isa Erlang
        t <= 0.0 && return 0.0
        isinf(t) && return 1.0
        k = Float64(Distributions.shape(d))
        θ = Float64(Distributions.scale(d))
        if t / θ == 0.0
            lp = k * (log(t) - log(θ)) - SpecialFunctions.loggamma(k + 1.0)
            return lp < -745.1332191019412 ? 0.0 : clamp(exp(lp), 0.0, 1.0)
        end
        return Float64(Distributions.cdf(d, t))
    elseif d isa Distributions.MixtureModel
        ps = Distributions.probs(d)
        cs = Distributions.components(d)
        acc = 0.0
        @inbounds for i in eachindex(cs)
            pi = Float64(ps[i])
            pi > 0.0 && (acc += pi * _safe_cdf(cs[i], t))
        end
        return clamp(acc, 0.0, 1.0)
    elseif d isa Distributions.Censored
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        t < lo && return 0.0
        t >= hi && return 1.0
        return _safe_cdf(d.uncensored, t)
    elseif d isa Distributions.LocationScale
        μ_ls = Float64(d.μ)
        σ_ls = Float64(d.σ)
        if σ_ls > 0.0
            return _safe_cdf(d.ρ, _affine_inv_snap(t, μ_ls, σ_ls, d.ρ))
        elseif σ_ls < 0.0
            return _surv_inclusive_comp(d.ρ, _affine_inv_snap(t, μ_ls, σ_ls, d.ρ))
        else
            return t >= μ_ls ? 1.0 : 0.0
        end
    elseif d isa Distributions.Truncated
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        t < lo && return 0.0
        t >= hi && return 1.0
        s = _safe_ccdf(d, t)
        if s >= 0.5
            # R25-M18 / R26-M5: Avoid 1 - s cancellation on small lower-tail truncated CDFs,
            # and avoid c_t - c_lo cancellation when c_lo >= 0.5 by using log-space _safe_logcdf.
            tp = _trunc_total_mass(d)
            if tp > 1e-12
                c_lo = if isfinite(lo)
                    lc_lo = _safe_logcdf_strict(d.untruncated, lo)
                    isfinite(lc_lo) ? exp(lc_lo) : 0.0
                else
                    0.0
                end
                if c_lo < 0.5
                    c_t = _safe_cdf(d.untruncated, t)
                    if isfinite(c_t) && isfinite(c_lo) && c_t >= c_lo
                        return clamp((c_t - c_lo) / tp, 0.0, 1.0)
                    end
                else
                    lc_t = _safe_logcdf(d, t)
                    if isfinite(lc_t)
                        return clamp(exp(lc_t), 0.0, 1.0)
                    end
                end
            else
                lc_t = _safe_logcdf(d, t)
                if isfinite(lc_t)
                    return clamp(exp(lc_t), 0.0, 1.0)
                end
            end
        end
        return clamp(1.0 - s, 0.0, 1.0)
    end
    s = _safe_ccdf(d, t)
    if s >= 0.5
        c = try Float64(Distributions.cdf(d, t)) catch; NaN end
        if isfinite(c) && 0.0 <= c <= 1.0
            return c
        end
    end
    return clamp(1.0 - s, 0.0, 1.0)
end

function _bounded_discrete_trunc_bounds(d::Distributions.Truncated)::Tuple{Bool, Int, Int}
    du = d.untruncated
    _is_integer_lattice_dist(du) || return (false, 0, -1)
    lo = _bound_lo(d.lower)
    hi = _bound_hi(d.upper)
    (isfinite(lo) && isfinite(hi)) || return (false, 0, -1)
    d_lo = try Float64(Distributions.minimum(du)) catch; -Inf end
    d_hi = try Float64(Distributions.maximum(du)) catch; Inf end
    a = max(lo, d_lo)
    b = min(hi, d_hi)
    (isfinite(a) && isfinite(b)) || return (false, 0, -1)
    k_lo_f = ceil(a)
    k_hi_f = floor(b)
    (k_lo_f <= k_hi_f && (k_hi_f - k_lo_f) <= 10_000.0 &&
     abs(k_lo_f) < Float64(typemax(Int) - 1024) && abs(k_hi_f) < Float64(typemax(Int) - 1024)) || return (false, 0, -1)
    return (true, Int(k_lo_f), Int(k_hi_f))
end

function _bounded_discrete_trunc_logccdf(d::Distributions.Truncated, t::Float64, k_lo::Int, k_hi::Int)::Float64
    n_k = k_hi - k_lo + 1
    lps = Vector{Float64}(undef, n_k)
    m_all = -Inf
    m_gt = -Inf
    du = d.untruncated
    @inbounds for idx in 1:n_k
        k = k_lo + idx - 1
        lp = Float64(Distributions.logpdf(du, k))
        lps[idx] = lp
        lp > m_all && (m_all = lp)
        if Float64(k) > t && lp > m_gt
            m_gt = lp
        end
    end
    (isfinite(m_all) && isfinite(m_gt)) || return -Inf
    z_all = 0.0
    z_gt = 0.0
    @inbounds for idx in 1:n_k
        lp = lps[idx]
        isfinite(lp) || continue
        z_all += exp(lp - m_all)
        if Float64(k_lo + idx - 1) > t
            z_gt += exp(lp - m_gt)
        end
    end
    (z_all > 0.0 && z_gt > 0.0) || return -Inf
    return min(0.0, (m_gt + log(z_gt)) - (m_all + log(z_all)))
end

function _bounded_discrete_trunc_inv_logccdf(d::Distributions.Truncated, target_lc::Float64, k_lo::Int, k_hi::Int)::Float64
    n_k = k_hi - k_lo + 1
    lps = Vector{Float64}(undef, n_k)
    m_all = -Inf
    du = d.untruncated
    @inbounds for idx in 1:n_k
        lp = Float64(Distributions.logpdf(du, k_lo + idx - 1))
        lps[idx] = lp
        lp > m_all && (m_all = lp)
    end
    isfinite(m_all) || return Float64(k_lo)
    ws = Vector{Float64}(undef, n_k)
    z_all = 0.0
    @inbounds for idx in 1:n_k
        w = isfinite(lps[idx]) ? exp(lps[idx] - m_all) : 0.0
        ws[idx] = w
        z_all += w
    end
    z_all > 0.0 || return Float64(k_lo)
    if target_lc >= -0.6931471805599453
        u_target = (-expm1(target_lc)) * z_all
        acc = 0.0
        @inbounds for idx in 1:n_k
            acc += ws[idx]
            if acc >= u_target
                return Float64(k_lo + idx - 1)
            end
        end
        return Float64(k_hi)
    else
        # Log-space reverse accumulation via log-sum-exp avoids linear exp(target_lc) underflow
        log_z_all = m_all + log(z_all)
        log_tail = -Inf
        @inbounds for idx in n_k:-1:1
            lp_i = lps[idx]
            lc_gt = isfinite(log_tail) ? (log_tail - log_z_all) : -Inf
            log_ge = _log_add_exp_f64(log_tail, lp_i)
            lc_ge = isfinite(log_ge) ? (log_ge - log_z_all) : -Inf
            if lc_gt <= target_lc && (idx == 1 || lc_ge > target_lc)
                return Float64(k_lo + idx - 1)
            end
            log_tail = log_ge
        end
        return Float64(k_lo)
    end
end

@inline function _safe_logccdf(d::UnivariateDistribution, t::Float64)::Float64
    if d isa Dirac
        return t < Float64(d.value) ? 0.0 : -Inf
    elseif d isa LogNormal && Float64(d.σ) == 0.0
        v = exp(Float64(d.μ))
        return isinf(v) ? ((isinf(t) && t > 0.0) ? -Inf : 0.0) : (t < v ? 0.0 : -Inf)
    elseif d isa Distributions.MixtureModel
        ps = Distributions.probs(d)
        cs = Distributions.components(d)
        m = -Inf
        lws = Vector{Float64}(undef, length(cs))
        @inbounds for i in eachindex(cs)
            pi = Float64(ps[i])
            lw = pi > 0.0 ? (log(pi) + _safe_logccdf(cs[i], t)) : -Inf
            lws[i] = lw
            lw > m && (m = lw)
        end
        isfinite(m) || return -Inf
        acc = 0.0
        @inbounds for lw in lws
            isfinite(lw) && (acc += exp(lw - m))
        end
        return min(0.0, m + log(acc))
    elseif d isa Distributions.Censored
        t < _bound_lo(d.lower) && return 0.0
        t >= _bound_hi(d.upper) && return -Inf
        return _safe_logccdf(d.uncensored, t)
    elseif d isa Distributions.Truncated
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        t < lo && return 0.0
        if t == lo && !_dist_has_atoms(d.untruncated)
            return 0.0
        end
        t >= hi && return -Inf
        tp = _trunc_total_mass(d)
        # Check bounded discrete log-PMF BEFORE untruncated logccdf early-return (handles far-tail underflow)
        if tp <= 1e-12
            ok_bd, k_lo_bd, k_hi_bd = _bounded_discrete_trunc_bounds(d)
            if ok_bd
                return _bounded_discrete_trunc_logccdf(d, t, k_lo_bd, k_hi_bd)
            end
        end
        lc_t = _safe_logccdf(d.untruncated, t)
        isfinite(lc_t) || return -Inf
        lc_lo = isfinite(lo) ? _safe_logsurv_inclusive(d.untruncated, lo) : 0.0
        lc_hi = isfinite(hi) ? _safe_logccdf(d.untruncated, hi) : -Inf
        if isfinite(lc_hi) && lc_hi >= lc_lo
            ok_bd, k_lo_bd, k_hi_bd = _bounded_discrete_trunc_bounds(d)
            if ok_bd
                return _bounded_discrete_trunc_logccdf(d, t, k_lo_bd, k_hi_bd)
            end
        end
        # Deep left-tail truncation: when logccdf(hi) ≈ logccdf(t) ≈ 0.0, compute log S_trunc in logcdf-space
        if isfinite(hi) && (lc_hi >= lc_t || lc_hi >= lc_lo)
            lf_hi = _safe_logcdf(d.untruncated, hi)
            lf_t = _safe_logcdf(d.untruncated, t)
            lf_lo = isfinite(lo) ? _safe_logcdf_strict(d.untruncated, lo) : -Inf
            if isfinite(lf_hi)
                log_num = (isfinite(lf_t) && lf_t < lf_hi) ? (lf_hi + log(-expm1(lf_t - lf_hi))) :
                          (isfinite(lf_t) ? -Inf : lf_hi)
                log_den = (isfinite(lf_lo) && lf_lo < lf_hi) ? (lf_hi + log(-expm1(lf_lo - lf_hi))) : lf_hi
                return (isfinite(log_num) && isfinite(log_den)) ? min(0.0, log_num - log_den) : -Inf
            end
            return -Inf
        end
        l_tp = if tp > 1e-200
            log(tp)
        elseif isfinite(lc_lo)
            (isfinite(lc_hi) && lc_hi < lc_lo) ? (lc_lo + log(-expm1(lc_hi - lc_lo))) : lc_lo
        else
            -Inf
        end
        isfinite(l_tp) || return -Inf
        if isfinite(lc_hi)
            diff_hi = lc_hi - lc_t
            diff_hi >= 0.0 && return -Inf
            return min(0.0, lc_t + log(-expm1(diff_hi)) - l_tp)
        end
        return min(0.0, lc_t - l_tp)
    elseif d isa Distributions.LocationScale
        μ_ls = Float64(d.μ)
        σ_ls = Float64(d.σ)
        if σ_ls > 0.0
            return _safe_logccdf(d.ρ, _affine_inv_snap(t, μ_ls, σ_ls, d.ρ))
        elseif σ_ls < 0.0
            return _safe_logcdf_strict(d.ρ, _affine_inv_snap(t, μ_ls, σ_ls, d.ρ))
        else
            return t < μ_ls ? 0.0 : -Inf
        end
    elseif d isa Weibull
        t <= 0.0 && return 0.0
        isinf(t) && return -Inf
        α = Float64(Distributions.shape(d))
        θ = Float64(Distributions.scale(d))
        log_z = _log_ratio_near(t, θ)
        return -exp(α * log_z)
    elseif d isa Gamma || d isa Erlang
        t <= 0.0 && return 0.0
        isinf(t) && return -Inf
        k = Float64(Distributions.shape(d))
        θ = Float64(Distributions.scale(d))
        z = t / θ
        if z == 0.0
            lp = k * (log(t) - log(θ)) - SpecialFunctions.loggamma(k + 1.0)
            return lp < -745.1332191019412 ? 0.0 : (lp > -0.6931471805599453 ? log(-expm1(lp)) : log1p(-exp(lp)))
        end
        if k > 50.0
            isinf(z) && return -Inf
            p, q = SpecialFunctions.gamma_inc(k, z, 0)
            if !(q > floatmin(Float64) && isfinite(q))
                return Float64(_gamma_logq_ad(k, z))
            end
            return q > 0.5 ? log1p(-p) : log(q)
        end
        return Float64(Distributions.logccdf(d, t))
    elseif d isa DiscreteUnivariateDistribution && !(d isa Distributions.DiscreteNonParametric) && t >= Float64(typemax(Int) - 1024)
        if d isa Geometric
            p = Float64(Distributions.succprob(d))
            return p <= 0.0 ? 0.0 : (p >= 1.0 ? -Inf : (floor(t) + 1.0) * log1p(-p))
        end
        return try Float64(Distributions.logccdf(d, t)) catch; -Inf end
    end
    return Float64(Distributions.logccdf(d, t))
end

@inline function _prob_at_inf(d::UnivariateDistribution)::Float64
    if d isa Dirac
        return isinf(Float64(d.value)) && Float64(d.value) > 0.0 ? 1.0 : 0.0
    elseif d isa LogNormal && Float64(d.σ) == 0.0
        return isinf(exp(Float64(d.μ))) ? 1.0 : 0.0
    elseif d isa Exponential || d isa Gamma || d isa Erlang || d isa Weibull
        return isinf(Float64(Distributions.scale(d))) ? 1.0 : 0.0
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        acc = 0.0
        @inbounds for i in eachindex(xs)
            if isinf(Float64(xs[i])) && Float64(xs[i]) > 0.0
                acc += Float64(ps[i])
            end
        end
        return acc
    elseif d isa Distributions.LocationScale
        return Float64(d.σ) > 0.0 ? _prob_at_inf(d.ρ) : 0.0
    elseif d isa Distributions.Censored
        return isinf(_bound_hi(d.upper)) ? _prob_at_inf(d.uncensored) : 0.0
    elseif d isa Distributions.Truncated
        isinf(_bound_hi(d.upper)) || return 0.0
        p_u = _prob_at_inf(d.untruncated)
        p_u > 0.0 || return 0.0
        tp = _trunc_total_mass(d)
        if tp > 1e-200
            return clamp(p_u / tp, 0.0, 1.0)
        end
        lo = _bound_lo(d.lower)
        lc_lo = isfinite(lo) ? _safe_logsurv_inclusive(d.untruncated, lo) : 0.0
        return isfinite(lc_lo) ? clamp(exp(log(p_u) - lc_lo), 0.0, 1.0) : 1.0
    elseif d isa Distributions.MixtureModel
        ps = Distributions.probs(d)
        cs = Distributions.components(d)
        acc = 0.0
        @inbounds for i in eachindex(cs)
            acc += Float64(ps[i]) * _prob_at_inf(cs[i])
        end
        return acc
    end
    return 0.0
end

@inline function _surv_strict_comp(d::UnivariateDistribution, t::Float64)::Float64
    return _safe_ccdf(d, t)
end

@inline function _surv_inclusive_comp(d::UnivariateDistribution, t::Float64)::Float64
    if d isa Dirac
        return t <= Float64(d.value) ? 1.0 : 0.0
    elseif _dist_has_atoms(d)
        return clamp(_surv_strict_comp(d, t) + _atom_prob_comp(d, t), 0.0, 1.0)
    end
    return _surv_strict_comp(d, t)
end

@inline function _atom_prob_comp(d::UnivariateDistribution, t::Float64)::Float64
    if d isa Dirac
        return t == Float64(_primal_f64(d.value)) ? 1.0 : 0.0
    elseif d isa LogNormal && Float64(_primal_f64(d.σ)) == 0.0
        return t == exp(Float64(_primal_f64(d.μ))) ? 1.0 : 0.0
    elseif d isa Distributions.Censored
        p = 0.0
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        if isfinite(lo) && t == lo
            p += _dist_partype(d.uncensored) <: AbstractFloat ? _safe_cdf(d.uncensored, lo) :
                 clamp(exp(Float64(_primal_f64(_logcdf_inclusive_ad(d.uncensored, lo, 0.0)))), 0.0, 1.0)
        end
        if isfinite(hi) && t == hi
            p += if _dist_partype(d.uncensored) <: AbstractFloat
                hi > lo ? _surv_inclusive_comp(d.uncensored, hi) : _safe_ccdf(d.uncensored, hi)
            else
                ls = hi > lo ? _logsurv_ge_ad(d.uncensored, hi, 0.0) : _logccdf_ad(d.uncensored, hi, 0.0)
                clamp(exp(Float64(_primal_f64(ls))), 0.0, 1.0)
            end
        end
        if t > lo && t < hi && _dist_has_atoms(d.uncensored)
            p += _atom_prob_comp(d.uncensored, t)
        end
        return clamp(p, 0.0, 1.0)
    elseif d isa Distributions.MixtureModel
        ps = Distributions.probs(d)
        cs = Distributions.components(d)
        acc = 0.0
        @inbounds for i in eachindex(cs)
            pi = Float64(_primal_f64(ps[i]))
            pi > 0.0 && (acc += pi * _atom_prob_comp(cs[i], t))
        end
        return clamp(acc, 0.0, 1.0)
    elseif d isa Distributions.Truncated
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        (t >= lo && t <= hi) || return 0.0
        if !(_dist_partype(d) <: AbstractFloat)
            p_u = _atom_prob_comp(d.untruncated, t)
            p_u > 0.0 || return 0.0
            logZ = Float64(_primal_f64(_trunc_logZ_ad(d.untruncated, lo, hi, 0.0, 0.0)))
            return isfinite(logZ) ? clamp(exp(log(p_u) - logZ), 0.0, 1.0) : 0.0
        end
        tp = _trunc_total_mass(d)
        if tp > 1e-200
            p_u = _atom_prob_comp(d.untruncated, t)
            p_u > 0.0 && return clamp(p_u / tp, 0.0, 1.0)
        end
        lp = _log_atom_prob_comp(d, t)
        return isfinite(lp) ? clamp(exp(lp), 0.0, 1.0) : 0.0
    elseif d isa Distributions.LocationScale
        μ_ls = Float64(_primal_f64(d.μ))
        σ_ls = Float64(_primal_f64(d.σ))
        if σ_ls == 0.0
            return t == μ_ls ? 1.0 : 0.0
        end
        if _dist_has_atoms(d.ρ)
            u = _affine_inv_snap(t, μ_ls, σ_ls, d.ρ)
            p = _atom_prob_comp(d.ρ, u)
            if p > 0.0
                return p
            end
            if d.ρ isa Distributions.DiscreteNonParametric
                xs = Distributions.support(d.ρ)
                ps = Distributions.probs(d.ρ)
                acc = 0.0
                @inbounds for i in eachindex(xs)
                    xi = Float64(_primal_f64(xs[i]))
                    if isfinite(xi) && (μ_ls + σ_ls * xi == t)
                        acc += Float64(_primal_f64(ps[i]))
                    end
                end
                return clamp(acc, 0.0, 1.0)
            end
        end
        return 0.0
    elseif d isa Distributions.DiscreteNonParametric
        return Float64(_primal_f64(Distributions.pdf(d, t)))
    elseif d isa DiscreteUnivariateDistribution
        if t >= Float64(typemax(Int) - 1024) || !isinteger(t)
            return 0.0
        end
        return Float64(_primal_f64(Distributions.pdf(d, t)))
    end
    return 0.0
end

@inline function _dist_has_atoms(d::UnivariateDistribution)::Bool
    if d isa Dirac || d isa DiscreteUnivariateDistribution || d isa Distributions.Censored
        return true
    elseif d isa LogNormal
        return _primal_f64(d.σ) == 0.0
    elseif d isa Distributions.LocationScale
        return _primal_f64(d.σ) == 0.0 || _dist_has_atoms(d.ρ)
    elseif d isa Distributions.Truncated
        return _dist_has_atoms(d.untruncated)
    elseif d isa Distributions.MixtureModel
        return any(_dist_has_atoms, Distributions.components(d))
    end
    return false
end

@inline function _dist_has_continuous_part(d::UnivariateDistribution)::Bool
    if d isa Dirac || d isa DiscreteUnivariateDistribution
        return false
    elseif d isa LogNormal
        return _primal_f64(d.σ) != 0.0
    elseif d isa Distributions.Censored
        return _dist_has_continuous_part(d.uncensored)
    elseif d isa Distributions.Truncated
        return _dist_has_continuous_part(d.untruncated)
    elseif d isa Distributions.LocationScale
        return Float64(d.σ) != 0.0 && _dist_has_continuous_part(d.ρ)
    elseif d isa Distributions.MixtureModel
        ps = Distributions.probs(d)
        cs = Distributions.components(d)
        return any(i -> Float64(ps[i]) > 0.0 && _dist_has_continuous_part(cs[i]), eachindex(cs))
    end
    return true
end

function _gl32_interval(f::Function, a::Float64, b::Float64)::Float64
    h = b - a
    h <= 0.0 && return 0.0
    acc = 0.0
    @inbounds for i in eachindex(_GL32_NODES)
        acc += _GL32_WEIGHTS[i] * f(a + h * _GL32_NODES[i])
    end
    return acc * h
end

function _adapt_gl_quad(f::Function, a::Float64, b::Float64;
                        rtol::Float64 = 1e-10, atol::Float64 = 1e-13,
                        maxdepth::Int = 12)::Float64
    b <= a && return 0.0
    q_full = _gl32_interval(f, a, b)
    function _rec(lo::Float64, hi::Float64, q_lo_hi::Float64, depth::Int)::Float64
        mid = _safe_midpoint(lo, hi)
        if depth <= 0 || mid == lo || mid == hi
            return q_lo_hi
        end
        ql = _gl32_interval(f, lo, mid)
        qr = _gl32_interval(f, mid, hi)
        q2 = ql + qr
        if isfinite(q2) && abs(q2 - q_lo_hi) <= max(atol, rtol * abs(q2))
            return q2
        end
        return _rec(lo, mid, ql, depth - 1) + _rec(mid, hi, qr, depth - 1)
    end
    return _rec(a, b, q_full, maxdepth)
end

@inline _safe_floor_int(x::Float64)::Int =
    (!isfinite(x) || x >= Float64(typemax(Int) - 1024)) ? (typemax(Int) - 1024) :
    (x <= 0.0 ? 0 : floor(Int, x))

function _collect_discrete_atoms!(atoms::Vector{Float64}, dists::AbstractVector{<:UnivariateDistribution},
                                  t_cap::Float64, lo_min::Float64 = 0.0)
    has_int_disc = false
    for d in dists
        if d isa Dirac
            v = Float64(d.value)
            if isfinite(v) && lo_min <= v <= t_cap
                push!(atoms, v)
            end
        elseif d isa LogNormal && Float64(d.σ) == 0.0
            v = exp(Float64(d.μ))
            if isfinite(v) && lo_min <= v <= t_cap
                push!(atoms, v)
            end
        elseif d isa Distributions.Censored
            lo = _bound_lo(d.lower)
            hi = _bound_hi(d.upper)
            if isfinite(lo) && lo_min <= lo <= t_cap && _safe_cdf(d.uncensored, lo) > 0.0
                push!(atoms, lo)
            end
            if isfinite(hi) && lo_min <= hi <= t_cap && _surv_inclusive_comp(d.uncensored, hi) > 0.0
                push!(atoms, hi)
            end
            if _dist_has_atoms(d.uncensored)
                sub_atoms = Float64[]
                _collect_discrete_atoms!(sub_atoms, UnivariateDistribution[d.uncensored], min(t_cap, hi), max(lo_min, lo))
                for ta in sub_atoms
                    if ta > lo && ta < hi && lo_min <= ta <= t_cap
                        push!(atoms, ta)
                    end
                end
            end
        elseif d isa Distributions.MixtureModel
            ps = Distributions.probs(d)
            cs = Distributions.components(d)
            for i in eachindex(cs)
                Float64(ps[i]) > 0.0 || continue
                _dist_has_atoms(cs[i]) || continue
                _collect_discrete_atoms!(atoms, UnivariateDistribution[cs[i]], t_cap, lo_min)
            end
        elseif d isa Distributions.Truncated
            lo = _bound_lo(d.lower)
            hi = _bound_hi(d.upper)
            if _dist_has_atoms(d.untruncated)
                sub_atoms = Float64[]
                _collect_discrete_atoms!(sub_atoms, UnivariateDistribution[d.untruncated], min(t_cap, hi), max(lo_min, lo))
                for ta in sub_atoms
                    if ta >= lo && ta <= hi && lo_min <= ta <= t_cap
                        push!(atoms, ta)
                    end
                end
            end
        elseif d isa Distributions.LocationScale
            μ_ls = Float64(d.μ)
            σ_ls = Float64(d.σ)
            if σ_ls == 0.0
                if isfinite(μ_ls) && lo_min <= μ_ls <= t_cap
                    push!(atoms, μ_ls)
                end
            elseif _dist_has_atoms(d.ρ)
                sub_atoms = Float64[]
                pad_lo = isfinite(lo_min) ? (16.0 * eps(max(abs(lo_min), abs(μ_ls), 1.0)) / abs(σ_ls)) : 0.0
                pad_cap = isfinite(t_cap) ? (16.0 * eps(max(abs(t_cap), abs(μ_ls), 1.0)) / abs(σ_ls)) : 0.0
                if σ_ls > 0.0
                    sub_lo = isfinite(lo_min) ? ((lo_min - μ_ls) / σ_ls - pad_lo) : -Inf
                    sub_cap = isfinite(t_cap) ? ((t_cap - μ_ls) / σ_ls + pad_cap) : Inf
                    _collect_discrete_atoms!(sub_atoms, UnivariateDistribution[d.ρ], sub_cap, sub_lo)
                else
                    # Negative scale σ < 0: lo_min <= μ + σ*sa <= t_cap => (t_cap - μ)/σ <= sa <= (lo_min - μ)/σ
                    sub_lo = isfinite(t_cap) ? ((t_cap - μ_ls) / σ_ls - pad_cap) : -Inf
                    sub_cap = isfinite(lo_min) ? ((lo_min - μ_ls) / σ_ls + pad_lo) : Inf
                    _collect_discrete_atoms!(sub_atoms, UnivariateDistribution[d.ρ], sub_cap, sub_lo)
                end
                for sa in sub_atoms
                    ta = μ_ls + σ_ls * sa
                    if isfinite(ta) && lo_min <= ta <= t_cap
                        push!(atoms, ta)
                    end
                end
            end
        elseif d isa Distributions.DiscreteNonParametric
            for x in Distributions.support(d)
                xf = Float64(x)
                if isfinite(xf) && lo_min <= xf <= t_cap
                    push!(atoms, xf)
                end
            end
        elseif d isa DiscreteUnivariateDistribution
            has_int_disc = true
        end
    end
    if has_int_disc
        # Enumerate integer atoms in [lo_min, t_cap] while joint survival > 1e-15 (bounded for safety)
        k_cap = isfinite(t_cap) ? (t_cap >= Float64(typemax(Int) - 1024) ? (typemax(Int) - 1024) :
                                   (t_cap <= Float64(typemin(Int) + 1024) ? (typemin(Int) + 1024) : floor(Int, t_cap))) :
                (typemax(Int) - 1024)
        k_lo_bound = isfinite(lo_min) ? (lo_min <= Float64(typemin(Int) + 1024) ? (typemin(Int) + 1024) :
                                         (lo_min >= Float64(typemax(Int) - 1024) ? (typemax(Int) - 1024) : ceil(Int, lo_min))) :
                     (typemin(Int) + 1024)
        # Fast-path degenerate Binomial(n, 0|1) and skip zero-mass lower tails via quantile/minimum
        k_start = typemax(Int)
        for d in dists
            if d isa Distributions.Binomial
                p_b = Float64(Distributions.succprob(d))
                if p_b == 0.0
                    lo_min <= 0.0 <= t_cap && push!(atoms, 0.0)
                    continue
                elseif p_b == 1.0
                    nf = Float64(Distributions.ntrials(d))
                    lo_min <= nf <= t_cap && push!(atoms, nf)
                    continue
                end
            end
            if d isa DiscreteUnivariateDistribution && !(d isa Distributions.DiscreteNonParametric) &&
               !(d isa Dirac) && !(d isa Distributions.LocationScale) && !(d isa Distributions.Censored) &&
               !(d isa Distributions.MixtureModel) && !(d isa Distributions.Truncated)
                # R24-M27: Use window-relative lower quantile invlogcdf(d, logcdf(d, k_cap) + log(1e-15))
                # so low-mass discrete truncation windows (e.g. truncated(Poisson(100), 0, 31)) keep all significant atoms.
                lc_cap = isfinite(t_cap) ? _safe_logcdf(d, Float64(k_cap)) : 0.0
                target_lc_lo = (isfinite(lc_cap) ? lc_cap : 0.0) - 34.538776394910684
                d_lo = try
                    ql = if isfinite(lc_cap) && lc_cap < -1.0
                        Float64(Distributions.invlogcdf(d, target_lc_lo))
                    else
                        Float64(Distributions.quantile(d, 1e-15))
                    end
                    isfinite(ql) ? max(k_lo_bound, floor(Int, ql) - 1) : k_lo_bound
                catch
                    ml = try Float64(Distributions.minimum(d)) catch; lo_min end
                    isfinite(ml) ? max(k_lo_bound, ceil(Int, ml)) : k_lo_bound
                end
                if d_lo > k_cap || (isfinite(lc_cap) && lc_cap < -20.0 && d_lo > k_lo_bound &&
                                    _safe_logcdf(d, Float64(d_lo - 1)) > target_lc_lo)
                    ml = try Float64(Distributions.minimum(d)) catch; lo_min end
                    d_lo = isfinite(ml) ? max(k_lo_bound, ceil(Int, ml)) : k_lo_bound
                end
                k_start = min(k_start, d_lo)
            end
        end
        if k_start <= k_cap && k_start < typemax(Int)
            # Compute baseline log-survival at k_start so far-tail truncated windows don't break on absolute 1e-15
            log_surv_start = 0.0
            for d in dists
                ls0 = _safe_logsurv_inclusive(d, Float64(k_start))
                if !isfinite(ls0)
                    log_surv_start = -Inf
                    break
                end
                log_surv_start += ls0
            end
            k = k_start
            steps = 0
            max_steps = 100_000
            rel_surv_last = 1.0
            while k <= k_cap && steps <= max_steps
                tf = Float64(k)
                push!(atoms, tf)
                log_surv = 0.0
                for d in dists
                    ls = _safe_logccdf(d, tf)
                    if !isfinite(ls)
                        log_surv = -Inf
                        break
                    end
                    log_surv += ls
                end
                if !isfinite(log_surv)
                    rel_surv_last = 0.0
                    break
                end
                rel_log = isfinite(log_surv_start) ? (log_surv - log_surv_start) : log_surv
                rel_surv_last = rel_log < -700.0 ? 0.0 : exp(rel_log)
                rel_log < -34.538776394910684 && break  # relative survival < 1e-15
                k += 1
                steps += 1
            end
            if k <= k_cap && steps > max_steps && rel_surv_last > 1e-12
                throw(DomainError(k, "Competing discrete clock support enumeration exceeded $max_steps integer atoms with remaining joint survival $rel_surv_last; use continuous or `DiscreteNonParametric` distributions for extreme-support clocks."))
            end
        end
    end
    return atoms
end

"""
    surrogate_rates_competing(dists) -> (rates, probs, mean_min)

Compute the exact moment-and-routing-matched Markovian surrogate rates for
`CompetingRisks` (ADR-001):
`q_k = π_k / E[min_j τ_j]`, where `π_k = P(k wins)` (using first-index tie-breaking
on simultaneous discrete/Dirac atoms, matching the runtime solvers).
Handles exact `Exponential`, `Dirac` deadlines, discrete distributions, narrow/concentrated
continuous distributions, and arbitrary mixed combinations.
"""
function surrogate_rates_competing(dists::AbstractVector{<:UnivariateDistribution})
    K = length(dists)
    K >= 1 || throw(ArgumentError("Need at least one competing exit distribution."))
    if K == 1
        m = _dist_mean_safe(dists[1])
        return (rates = [m == 0.0 ? Inf : (isinf(m) ? 0.0 : 1.0 / m)], probs = [1.0], mean_min = m)
    end
    # R24-H9: Strip clocks that never fire (P(D = Inf) == 1) before single-clock / Pareto dispatch
    active_idxs = Int[k for k in 1:K if _prob_at_inf(dists[k]) < 1.0]
    if isempty(active_idxs)
        probs = zeros(Float64, K)
        probs[1] = 1.0
        return (rates = zeros(Float64, K), probs = probs, mean_min = Inf)
    elseif length(active_idxs) < K
        sub = surrogate_rates_competing(dists[active_idxs])
        rates_full = zeros(Float64, K)
        probs_full = zeros(Float64, K)
        @inbounds for (j, k) in enumerate(active_idxs)
            rates_full[k] = sub.rates[j]
            probs_full[k] = sub.probs[j]
        end
        return (rates = rates_full, probs = probs_full, mean_min = sub.mean_min)
    end
    if all(d -> d isa Exponential, dists)
        scales = Float64[Float64(scale(d)) for d in dists]
        min_s = minimum(scales)
        if isinf(min_s)
            probs = zeros(Float64, K)
            probs[1] = 1.0
            return (rates = zeros(Float64, K), probs = probs, mean_min = Inf)
        elseif min_s == 0.0
            probs = zeros(Float64, K)
            i0 = findfirst(==(0.0), scales)
            probs[i0] = 1.0
            rates = Float64[k == i0 ? Inf : 0.0 for k in 1:K]
            return (rates = rates, probs = probs, mean_min = 0.0)
        end
        # Scale-normalized ratios avoid overflow/underflow at extreme scales (e.g. Exponential(1e-308))
        rel_w = Float64[min_s / s for s in scales]
        w_sum = sum(rel_w)
        probs = rel_w ./ w_sum
        mean_min = min_s / w_sum
        rates = Float64[1.0 / s for s in scales]
        return (rates = rates, probs = probs, mean_min = mean_min)
    end
    if all(d -> d isa Dirac && isinf(Float64(d.value)), dists)
        probs = zeros(Float64, K)
        probs[1] = 1.0
        return (rates = zeros(Float64, K), probs = probs, mean_min = Inf)
    end
    # R25-H14: Canonicalize degenerate point-mass LogNormal(μ, 0) to Dirac(exp(μ))
    if any(d -> d isa LogNormal && Float64(d.σ) == 0.0, dists)
        canon = UnivariateDistribution[
            (d isa LogNormal && Float64(d.σ) == 0.0) ? Dirac(exp(Float64(d.μ))) : d for d in dists
        ]
        return surrogate_rates_competing(canon)
    end
    # R25-H7: Exact analytical piecewise power-law solution for competing Pareto (+ optional Dirac(Inf)) clocks
    if any(d -> d isa Pareto, dists) &&
       all(d -> d isa Pareto || (d isa Dirac && isinf(Float64(d.value)) && Float64(d.value) > 0.0), dists)
        p_idxs = Int[k for k in 1:K if dists[k] isa Pareto]
        αs = Float64[dists[k] isa Pareto ? Float64(Distributions.shape(dists[k])) : 0.0 for k in 1:K]
        θs = Float64[dists[k] isa Pareto ? Float64(Distributions.scale(dists[k])) : Inf for k in 1:K]
        log_θs = Float64[isfinite(θs[k]) ? log(θs[k]) : Inf for k in 1:K]
        pts = Float64[0.0]
        for k in p_idxs
            push!(pts, θs[k])
        end
        sort!(pts)
        unique!(pts)
        probs_p = zeros(Float64, K)
        mean_p = pts[2]  # S(t) = 1 on [0, min θ]
        for idx_p in 2:(length(pts) - 1)
            a = pts[idx_p]
            b = pts[idx_p + 1]
            b <= a && continue
            la = log(a)
            α_max = 0.0
            log_sa = 0.0
            for k in p_idxs
                if θs[k] <= a
                    αs[k] > α_max && (α_max = αs[k])
                    log_sa += αs[k] * _log_ratio_near(θs[k], a)
                end
            end
            α_max > 0.0 || continue
            α_act_s = 0.0
            for k in p_idxs
                if θs[k] <= a
                    α_act_s += αs[k] / α_max
                end
            end
            α_act = α_max * α_act_s
            sa = exp(log_sa)
            dl = _log_ratio_near(b, a)
            ΔS = -sa * expm1(-α_act * dl)
            for k in p_idxs
                if θs[k] <= a
                    probs_p[k] += ((αs[k] / α_max) / α_act_s) * ΔS
                end
            end
            if abs(α_act - 1.0) < 1e-12
                mean_p += exp(la + log_sa + log(dl))
            elseif α_act < 1.0
                arg_m = (1.0 - α_act) * dl
                log_em = arg_m > 40.0 ? arg_m : log(expm1(arg_m))
                mean_p += exp(la + log_sa + log_em - log(1.0 - α_act))
            else
                arg_m = (1.0 - α_act) * dl
                log_em = arg_m < -40.0 ? 0.0 : log(-expm1(arg_m))
                log_am1 = isfinite(α_act) ? log(α_act - 1.0) : (log(α_max) + log(α_act_s))
                mean_p += exp(la + log_sa + log_em - log_am1)
            end
        end
        t_last = pts[end]
        lt_last = log(t_last)
        α_tot_max = 0.0
        log_slast = 0.0
        for k in p_idxs
            αs[k] > α_tot_max && (α_tot_max = αs[k])
            log_slast += αs[k] * _log_ratio_near(θs[k], t_last)
        end
        α_tot_s = 0.0
        for k in p_idxs
            α_tot_s += αs[k] / α_tot_max
        end
        α_tot = α_tot_max * α_tot_s
        s_last = exp(log_slast)
        for k in p_idxs
            probs_p[k] += ((αs[k] / α_tot_max) / α_tot_s) * s_last
        end
        if α_tot <= 1.0
            mean_p = Inf
        else
            log_am1 = isfinite(α_tot) ? log(α_tot - 1.0) : (log(α_tot_max) + log(α_tot_s))
            mean_p += exp(lt_last + log_slast - log_am1)
        end
        ps_p = sum(probs_p)
        ps_p > 0.0 && (probs_p ./= ps_p)
        rates_p = isinf(mean_p) ? zeros(Float64, K) : (probs_p ./ mean_p)
        return (rates = rates_p, probs = probs_p, mean_min = mean_p)
    end

    p_all_inf = 1.0
    for d in dists
        p_all_inf *= _prob_at_inf(d)
    end

    cont_idxs = Int[k for k in 1:K if _dist_has_continuous_part(dists[k])]
    atom_idxs = Int[k for k in 1:K if _dist_has_atoms(dists[k])]
    pure_disc_idxs = Int[k for k in atom_idxs if !(k in cont_idxs)]

    t_cap = Inf
    for d in dists
        hi_d = if d isa Dirac
            Float64(d.value)
        else
            try Float64(Distributions.maximum(d)) catch; Inf end
        end
        if !isnan(hi_d) && hi_d < t_cap
            t_cap = hi_d
        end
    end

    probs = zeros(Float64, K)

    if t_cap <= 0.0
        for k in 1:K
            pk = _atom_prob_comp(dists[k], 0.0)
            pk == 0.0 && continue
            for j in 1:K
                j == k && continue
                pk *= (j < k) ? _surv_strict_comp(dists[j], 0.0) : _surv_inclusive_comp(dists[j], 0.0)
            end
            probs[k] = pk
        end
        ps = sum(probs)
        if ps > 0.0
            probs ./= ps
        elseif t_cap > 0.0
            throw(ErrorException("surrogate_rates_competing: competing discrete distributions produced zero total exit mass on [0, $t_cap]."))
        end
        rates = Float64[p > 0.0 ? Inf : 0.0 for p in probs]
        return (rates = rates, probs = probs, mean_min = 0.0)
    end

    # Collect all discrete/Dirac atoms in [0, t_cap]
    atoms = Float64[]
    if !isempty(atom_idxs)
        _collect_discrete_atoms!(atoms, dists, t_cap)
        sort!(atoms)
        unique!(atoms)
    end

    # 1. Exact discrete/Dirac atom winning probabilities with first-index tie-breaking
    for ta in atoms
        for k in atom_idxs
            pk = _atom_prob_comp(dists[k], ta)
            pk <= 0.0 && continue
            for j in 1:K
                j == k && continue
                pk *= (j < k) ? _surv_strict_comp(dists[j], ta) : _surv_inclusive_comp(dists[j], ta)
                pk == 0.0 && break
            end
            probs[k] += pk
        end
    end

    # 2. Purely discrete/Dirac fast path: piecewise-constant joint survival between atoms
    if isempty(cont_idxs)
        mean_min = 0.0
        t_prev = 0.0
        for ta in atoms
            if ta > t_prev
                surv = 1.0
                for j in 1:K
                    surv *= _surv_strict_comp(dists[j], t_prev)
                    surv == 0.0 && break
                end
                mean_min += (ta - t_prev) * surv
                t_prev = ta
            end
        end
        if isfinite(t_cap) && t_cap > t_prev
            surv = 1.0
            for j in 1:K
                surv *= _surv_strict_comp(dists[j], t_prev)
                surv == 0.0 && break
            end
            mean_min += (t_cap - t_prev) * surv
        end
        if p_all_inf > 0.0
            mean_min = Inf
        end
        ps = sum(probs)
        if ps > 0.0
            probs ./= ps
        elseif t_cap > 0.0
            throw(ErrorException("surrogate_rates_competing: competing discrete distributions produced zero total exit mass on [0, $t_cap]."))
        end
        rates = mean_min == 0.0 ? Float64[p > 0.0 ? Inf : 0.0 for p in probs] :
                (isinf(mean_min) ? zeros(Float64, K) : probs ./ mean_min)
        return (rates = rates, probs = probs, mean_min = mean_min)
    end

    # 3. Mixed or purely continuous case: build knot partition combining discrete atoms
    #    and quantile/support knots of every continuous distribution (resolves narrow peaks!)
    knots = Float64[0.0]
    append!(knots, atoms)
    q_grid = (1e-9, 1e-6, 1e-3, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999,
              1.0 - 1e-6, 1.0 - 1e-9, 1.0 - 1e-12)
    for k in cont_idxs
        dk = dists[k]
        lo_k = try Float64(Distributions.minimum(dk)) catch; 0.0 end
        hi_k = try Float64(Distributions.maximum(dk)) catch; Inf end
        if isfinite(lo_k) && 0.0 < lo_k < t_cap
            push!(knots, lo_k)
        end
        if isfinite(hi_k) && 0.0 < hi_k < t_cap
            push!(knots, hi_k)
        end
        for q in q_grid
            xq = try Float64(Distributions.quantile(dk, q)) catch; NaN end
            if isfinite(xq) && 0.0 < xq < t_cap
                push!(knots, xq)
            end
        end
    end
    if isfinite(t_cap)
        push!(knots, t_cap)
    end
    sort!(knots)
    # R25-H9: Retain distinct representable knots (no 1e-13 relative collapsing that erases narrow peaks!)
    uniq_knots = Float64[knots[1]]
    for x in knots
        if x > uniq_knots[end]
            push!(uniq_knots, x)
        end
    end

    # Detect ultra-narrow continuous distributions whose winning probability should be integrated
    # in quantile coordinates q ∈ (0, 1) to avoid catastrophic pdf-resolution loss (e.g. LogNormal(0, 1e-15)).
    narrow_cont = falses(K)
    for k in cont_idxs
        dk = dists[k]
        # R26-H2: Mixed continuous+atom clocks (e.g. Censored) have atoms scored separately; never double-count via narrow_cont
        _dist_has_atoms(dk) && continue
        q_lo = try Float64(Distributions.quantile(dk, 1e-6)) catch; NaN end
        q_md = try Float64(Distributions.quantile(dk, 0.5)) catch; NaN end
        q_hi = try Float64(Distributions.quantile(dk, 1.0 - 1e-6)) catch; NaN end
        if isfinite(q_lo) && isfinite(q_md) && isfinite(q_hi) && q_hi >= q_lo &&
           (q_hi - q_lo) < 1e-6 * max(abs(q_md), 1e-300)
            narrow_cont[k] = true
            probs[k] += _adapt_gl_quad(q -> begin
                xq = _safe_quantile(dk, q)
                (isfinite(xq) && xq >= 0.0 && xq <= t_cap) || return 0.0
                s_other = 1.0
                @inbounds for j in 1:K
                    j == k && continue
                    s_other *= _surv_strict_comp(dists[j], xq)
                    s_other == 0.0 && return 0.0
                end
                s_other
            end, 0.0, 1.0)
        end
    end

    mean_min = 0.0
    for idx in 1:(length(uniq_knots) - 1)
        a = uniq_knots[idx]
        b = uniq_knots[idx + 1]
        b <= a && continue
        mid = _safe_midpoint(a, b)
        # Purely discrete/Dirac survival is constant on open interval (a, b)
        disc_surv = 1.0
        for j in pure_disc_idxs
            disc_surv *= _surv_strict_comp(dists[j], mid)
            disc_surv == 0.0 && break
        end
        disc_surv == 0.0 && continue

        mean_min += disc_surv * _adapt_gl_quad(t -> begin
            s_c = 1.0
            @inbounds for j in cont_idxs
                s_c *= _surv_strict_comp(dists[j], t)
                s_c == 0.0 && return 0.0
            end
            s_c
        end, a, b)

        for k in cont_idxs
            narrow_cont[k] && continue
            dk = dists[k]
            probs[k] += disc_surv * _adapt_gl_quad(t -> begin
                val = if dk isa Distributions.Censored
                    (t > _bound_lo(dk.lower) && t < _bound_hi(dk.upper)) ? Float64(Distributions.pdf(dk.uncensored, t)) : 0.0
                else
                    Float64(Distributions.pdf(dk, t))
                end
                (val == 0.0 || !isfinite(val)) && return 0.0
                @inbounds for j in cont_idxs
                    j == k && continue
                    val *= _surv_strict_comp(dists[j], t)
                    val == 0.0 && return 0.0
                end
                val
            end, a, b)
        end
    end

    # Remaining infinite tail [t_hi, ∞) when t_cap == Inf
    if isinf(t_cap)
        t_hi = uniq_knots[end]
        @inline function _pareto_tail_alpha(d_p::UnivariateDistribution)::Float64
            if d_p isa Pareto
                return Float64(Distributions.shape(d_p))
            elseif d_p isa Dirac
                v = Float64(d_p.value)
                return (isinf(v) && v > 0.0) ? 0.0 : Inf
            elseif d_p isa Distributions.DiscreteNonParametric
                xs = Distributions.support(d_p); ps = Distributions.probs(d_p)
                for i in eachindex(xs)
                    if Float64(ps[i]) > 0.0 && isinf(Float64(xs[i])) && Float64(xs[i]) > 0.0
                        return 0.0
                    end
                end
                return Inf
            elseif d_p isa Distributions.LocationScale
                σ = Float64(d_p.σ)
                if σ > 0.0
                    return _pareto_tail_alpha(d_p.ρ)
                elseif σ == 0.0
                    μ = Float64(d_p.μ)
                    return (isinf(μ) && μ > 0.0) ? 0.0 : Inf
                end
                return Inf
            elseif d_p isa Distributions.Truncated
                return isinf(_bound_hi(d_p.upper)) ? _pareto_tail_alpha(d_p.untruncated) : Inf
            elseif d_p isa Distributions.Censored
                return isinf(_bound_hi(d_p.upper)) ? _pareto_tail_alpha(d_p.uncensored) : Inf
            elseif d_p isa Distributions.MixtureModel
                ps_m = Distributions.probs(d_p); cs_m = Distributions.components(d_p)
                a_min = Inf
                for i in eachindex(cs_m)
                    Float64(ps_m[i]) > 0.0 && (a_min = min(a_min, _pareto_tail_alpha(cs_m[i])))
                end
                return a_min
            end
            return Inf
        end
        @inline function _is_plain_pareto_or_never(d_p::UnivariateDistribution, t_ref::Float64)::Bool
            if d_p isa Pareto
                return t_ref >= Float64(Distributions.scale(d_p))
            elseif d_p isa Dirac
                v = Float64(d_p.value)
                return isinf(v) && v > 0.0
            end
            return false
        end
        alpha_sum = 0.0
        for j in 1:K
            aj = _pareto_tail_alpha(dists[j])
            if !isfinite(aj)
                alpha_sum = Inf
                break
            end
            alpha_sum += aj
        end
        tail_diverges = alpha_sum <= 1.0
        tail_surv = 1.0
        for j in 1:K
            tail_surv *= _surv_strict_comp(dists[j], t_hi)
            tail_surv == 0.0 && break
        end
        if tail_diverges && tail_surv > 0.0
            mean_min = Inf
        end
        if !tail_diverges && isfinite(alpha_sum) && alpha_sum > 1.0 && tail_surv > 0.0 && t_hi > 0.0
            # Exact analytical tail integral for finite-mean Pareto / never-firing competing clocks
            # (valid even when tail_surv <= 1e-15 near the integrability boundary alpha_sum -> 1+).
            if all(j -> _is_plain_pareto_or_never(dists[j], t_hi), 1:K)
                mean_min += (t_hi * tail_surv) / (alpha_sum - 1.0)
                for k in cont_idxs
                    narrow_cont[k] && continue
                    if dists[k] isa Pareto
                        probs[k] += (Float64(Distributions.shape(dists[k])) / alpha_sum) * tail_surv
                    end
                end
            else
                # R24-H9: Power substitution u = (t_hi / t)^(alpha_sum - 1) over [u_ovf, 1.0]
                # where t stays safely finite (<= t_ovf), plus exact asymptotic Pareto remainder on [t_ovf, ∞).
                am1 = alpha_sum - 1.0
                inv_am1 = 1.0 / am1
                log_t_hi = log(t_hi)
                t_ovf = min(0.1 * floatmax(Float64), max(t_hi * 1e16, 1e200))
                if !isfinite(t_ovf) || t_ovf <= t_hi
                    t_ovf = t_hi
                end
                u_ovf = t_ovf > t_hi ? clamp(exp(am1 * (log_t_hi - log(t_ovf))), 0.0, 1.0) : 1.0
                if u_ovf < 1.0
                    mean_min += _adapt_gl_quad(u -> begin
                        u <= 0.0 && return 0.0
                        t = exp(log_t_hi - inv_am1 * log(u))
                        isfinite(t) || return 0.0
                        log_s = 0.0
                        @inbounds for j in 1:K
                            lsj = _safe_logccdf(dists[j], t)
                            isfinite(lsj) || return 0.0
                            log_s += lsj
                        end
                        val = exp(log_s - (alpha_sum * inv_am1) * log(u) + log_t_hi - log(am1))
                        isfinite(val) ? val : 0.0
                    end, u_ovf, 1.0)
                    for k in cont_idxs
                        narrow_cont[k] && continue
                        dk = dists[k]
                        probs[k] += _adapt_gl_quad(u -> begin
                            u <= 0.0 && return 0.0
                            t = exp(log_t_hi - inv_am1 * log(u))
                            isfinite(t) || return 0.0
                            lp_k = if dk isa Distributions.Censored
                                (t > _bound_lo(dk.lower) && t < _bound_hi(dk.upper)) ?
                                    (try Float64(Distributions.logpdf(dk.uncensored, t)) catch; -Inf end) : -Inf
                            else
                                try Float64(Distributions.logpdf(dk, t)) catch; -Inf end
                            end
                            if !isfinite(lp_k)
                                pv = if dk isa Distributions.Censored
                                    (t > _bound_lo(dk.lower) && t < _bound_hi(dk.upper)) ? Float64(Distributions.pdf(dk.uncensored, t)) : 0.0
                                else
                                    Float64(Distributions.pdf(dk, t))
                                end
                                lp_k = (isfinite(pv) && pv > 0.0) ? log(pv) : -Inf
                            end
                            isfinite(lp_k) || return 0.0
                            log_acc = lp_k
                            @inbounds for j in 1:K
                                j == k && continue
                                lsj = _safe_logccdf(dists[j], t)
                                isfinite(lsj) || return 0.0
                                log_acc += lsj
                            end
                            res_u = exp(log_acc + log_t_hi - log(am1) - (alpha_sum * inv_am1) * log(u))
                            isfinite(res_u) ? res_u : 0.0
                        end, u_ovf, 1.0)
                    end
                end
                # Analytic Pareto asymptotic remainder on [t_ovf, ∞)
                if u_ovf > 0.0
                    log_s_ovf = 0.0
                    for j in 1:K
                        lsj = _safe_logccdf(dists[j], t_ovf)
                        if !isfinite(lsj)
                            log_s_ovf = -Inf
                            break
                        end
                        log_s_ovf += lsj
                    end
                    if isfinite(log_s_ovf)
                        rem_mean = exp(log(t_ovf) + log_s_ovf - log(am1))
                        isfinite(rem_mean) && (mean_min += rem_mean)
                        s_ovf = exp(log_s_ovf)
                        if s_ovf > 0.0
                            for k in cont_idxs
                                narrow_cont[k] && continue
                                ak = _pareto_tail_alpha(dists[k])
                                if isfinite(ak) && ak > 0.0
                                    probs[k] += (ak / alpha_sum) * s_ovf
                                end
                            end
                        end
                    end
                end
            end
        elseif tail_surv > 1e-15
            if !tail_diverges
                s_tail = t_hi > 0.0 ? (t_hi * 0.25) : 1.0
                t_p1 = max(t_hi + 1.0, 1e100)
                t_p2 = 1e200
                s_p1 = 1.0; s_p2 = 1.0
                for j in 1:K
                    s_p1 *= _surv_strict_comp(dists[j], t_p1)
                    s_p2 *= _surv_strict_comp(dists[j], t_p2)
                end
                if s_p1 > 0.0 && s_p2 > 0.0 && (s_p2 * t_p2) >= 0.5 * (s_p1 * t_p1)
                    mean_min = Inf
                else
                    mean_min += _adapt_gl_quad(u -> begin
                        u >= 1.0 - 1e-14 && return 0.0
                        om = 1.0 - u
                        t = t_hi + s_tail * u / om
                        jac = s_tail / (om * om)
                        prod_s = 1.0
                        @inbounds for j in 1:K
                            prod_s *= _surv_strict_comp(dists[j], t)
                            prod_s == 0.0 && return 0.0
                        end
                        prod_s * jac
                    end, 0.0, 1.0)
                end
            end
            s_tail_p = t_hi > 0.0 ? (t_hi * 0.25) : 1.0
            for k in cont_idxs
                narrow_cont[k] && continue
                dk = dists[k]
                probs[k] += _adapt_gl_quad(u -> begin
                    u >= 1.0 - 1e-14 && return 0.0
                    om = 1.0 - u
                    t = t_hi + s_tail_p * u / om
                    jac = s_tail_p / (om * om)
                    val = if dk isa Distributions.Censored
                        (t > _bound_lo(dk.lower) && t < _bound_hi(dk.upper)) ? Float64(Distributions.pdf(dk.uncensored, t)) : 0.0
                    else
                        Float64(Distributions.pdf(dk, t))
                    end
                    (val == 0.0 || !isfinite(val)) && return 0.0
                    @inbounds for j in 1:K
                        j == k && continue
                        val *= _surv_strict_comp(dists[j], t)
                        val == 0.0 && return 0.0
                    end
                    val * jac
                end, 0.0, 1.0)
            end
        end
    end

    if p_all_inf > 0.0
        mean_min = Inf
    end
    ps = sum(probs)
    if ps > 0.0
        probs ./= ps
    end
    rates = mean_min == 0.0 ? Float64[p > 0.0 ? Inf : 0.0 for p in probs] :
            (isinf(mean_min) ? zeros(Float64, K) : probs ./ mean_min)
    return (rates = rates, probs = probs, mean_min = mean_min)
end

function surrogate_rates_composite(branch_probs::AbstractVector{<:Real},
                                   branch_dists::AbstractVector{<:UnivariateDistribution},
                                   ext_dists::AbstractVector{<:UnivariateDistribution})
    nb = length(branch_dists)
    ne = length(ext_dists)
    nb == length(branch_probs) && nb >= 1 ||
        throw(ArgumentError("branch_probs and branch_dists must have equal non-empty length."))
    if ne == 0
        sr = surrogate_rates_branching(branch_probs, branch_dists)
        return (branch_rates = sr.rates, ext_rates = Float64[],
                branch_probs = sr.probs, ext_probs = Float64[],
                mean_sojourn = sr.mean_sojourn)
    end
    p_br = _normalize_weights_safe(branch_probs)
    q_br = zeros(Float64, nb)
    q_ext = zeros(Float64, ne)
    mean_soj = 0.0
    for i in 1:nb
        pi = p_br[i]
        pi <= 0.0 && continue
        comp_dists = UnivariateDistribution[branch_dists[i]; ext_dists...]
        sr_i = surrogate_rates_competing(comp_dists)
        mean_soj += pi * sr_i.mean_min
        q_br[i] += pi * sr_i.probs[1]
        for j in 1:ne
            q_ext[j] += pi * sr_i.probs[1 + j]
        end
    end
    ps = sum(q_br) + sum(q_ext)
    if ps > 0.0
        q_br ./= ps
        q_ext ./= ps
    end
    br_rates = mean_soj == 0.0 ? Float64[q > 0.0 ? Inf : 0.0 for q in q_br] :
               (isinf(mean_soj) ? zeros(Float64, nb) : q_br ./ mean_soj)
    ex_rates = mean_soj == 0.0 ? Float64[q > 0.0 ? Inf : 0.0 for q in q_ext] :
               (isinf(mean_soj) ? zeros(Float64, ne) : q_ext ./ mean_soj)
    return (branch_rates = br_rates, ext_rates = ex_rates,
            branch_probs = q_br, ext_probs = q_ext,
            mean_sojourn = mean_soj)
end

# ---------------------------------------------------------------------------
# Compiled Autonomous Compartment Exit Spec & Shared Hop Sampler
# ---------------------------------------------------------------------------

"""
    CompiledAutonomousExit

Parameter-bound exit specification for a single autonomous compartment `u ∈ U`.
Consumed identically by both `SellkeFinalSize` and `SellkeIndividual` to guarantee
exact shared-noise pathwise identity (ADR-003, ADR-004).

Policies:
- `:absorbing` — no exits from `u`
- `:markov`    — exponential competing exits (sampled as total rate + categorical mark)
- `:competing` — independent latent clocks `min_k τ_k` (`CompetingRisks`)
- `:branching` — draw branch `k ~ Categorical(p)`, then `τ ~ D_k` (`BranchingSojourn`)
- `:composite` — `@branch` internal progression competing against external exit(s)
"""
struct CompiledAutonomousExit
    species_idx::Int
    policy::Symbol
    # For :markov / :competing
    rx_idxs::Vector{Int}
    dest_idxs::Vector{Union{Int, Nothing}}
    rates::Vector{Float64}
    dists::Vector{UnivariateDistribution}
    total_rate::Float64
    # For :branching / :composite (internal branch)
    branch_rx_idxs::Vector{Int}
    branch_dest_idxs::Vector{Union{Int, Nothing}}
    branch_probs::Vector{Float64}
    branch_dists::Vector{UnivariateDistribution}
    # For :composite (external competing exits)
    ext_rx_idxs::Vector{Int}
    ext_dest_idxs::Vector{Union{Int, Nothing}}
    ext_dists::Vector{UnivariateDistribution}
    # Optional enabling-time-dependent dwell evaluators (~ Dist(t))
    has_time_dep::Bool
    dist_fns::Vector{Any}
    dist_time_dep::Vector{Bool}
    ext_dist_fns::Vector{Any}
    ext_time_dep::Vector{Bool}
    p_sym::Dict{Symbol, Float64}
    # Matched @branch reaction indices whose evaluated weight was <= 0 (must still be suppressed in lowering/NGM)
    zero_branch_rx_idxs::Vector{Int}
end

@inline _is_active_auto_spec(spec::CompiledAutonomousExit)::Bool = spec.policy !== :absorbing

CompiledAutonomousExit(species_idx::Int, policy::Symbol,
                       rx_idxs::Vector{Int}, dest_idxs::Vector{Union{Int, Nothing}},
                       rates::Vector{Float64}, dists::Vector{UnivariateDistribution}, total_rate::Float64,
                       branch_rx_idxs::Vector{Int}, branch_dest_idxs::Vector{Union{Int, Nothing}},
                       branch_probs::Vector{Float64}, branch_dists::Vector{UnivariateDistribution},
                       ext_rx_idxs::Vector{Int}, ext_dest_idxs::Vector{Union{Int, Nothing}},
                       ext_dists::Vector{UnivariateDistribution}) =
    CompiledAutonomousExit(species_idx, policy, rx_idxs, dest_idxs, rates, dists, total_rate,
                           branch_rx_idxs, branch_dest_idxs, branch_probs, branch_dists,
                           ext_rx_idxs, ext_dest_idxs, ext_dists,
                           false, Any[], Bool[], Any[], Bool[], Dict{Symbol, Float64}(), Int[])

CompiledAutonomousExit(species_idx::Int, policy::Symbol,
                       rx_idxs::Vector{Int}, dest_idxs::Vector{Union{Int, Nothing}},
                       rates::Vector{Float64}, dists::Vector{UnivariateDistribution}, total_rate::Float64,
                       branch_rx_idxs::Vector{Int}, branch_dest_idxs::Vector{Union{Int, Nothing}},
                       branch_probs::Vector{Float64}, branch_dists::Vector{UnivariateDistribution},
                       ext_rx_idxs::Vector{Int}, ext_dest_idxs::Vector{Union{Int, Nothing}},
                       ext_dists::Vector{UnivariateDistribution},
                       has_time_dep::Bool, dist_fns::Vector{Any}, dist_time_dep::Vector{Bool},
                       ext_dist_fns::Vector{Any}, ext_time_dep::Vector{Bool}, p_sym::Dict{Symbol, Float64}) =
    CompiledAutonomousExit(species_idx, policy, rx_idxs, dest_idxs, rates, dists, total_rate,
                           branch_rx_idxs, branch_dest_idxs, branch_probs, branch_dists,
                           ext_rx_idxs, ext_dest_idxs, ext_dists,
                           has_time_dep, dist_fns, dist_time_dep, ext_dist_fns, ext_time_dep, p_sym, Int[])

@inline _dest_to_int(d::Nothing)::Int = 0
@inline _dest_to_int(d::Int)::Int = d

@inline function _div_total_rate(e::Float64, spec::CompiledAutonomousExit)::Float64
    tr = spec.total_rate
    if isfinite(tr)
        return e / tr
    end
    r_max = 0.0
    @inbounds for r in spec.rates
        r > r_max && (r_max = r)
    end
    if isfinite(r_max) && r_max > 0.0
        s_norm = 0.0
        @inbounds for r in spec.rates
            r > 0.0 && (s_norm += r / r_max)
        end
        return (e / s_norm) / r_max
    end
    return e / tr
end

"""
    _sample_autonomous_hop_int(noise::AbstractSellkeNoise, spec::CompiledAutonomousExit,
                               entity_id::UInt64, hop_step::Int) -> Tuple{Float64, Int, Int}

Zero-allocation concrete-return version of `sample_autonomous_hop` encoding `nothing`
destinations as `0`.
"""
@inline function _sample_autonomous_hop_int(noise::AbstractSellkeNoise, spec::CompiledAutonomousExit,
                                            entity_id::UInt64, hop_step::Int)::Tuple{Float64, Int, Int}
    pol = spec.policy
    if pol === :absorbing
        return (Inf, 0, 0)
    elseif pol === :markov
        e = draw_exp(noise, LANE_DWELL, entity_id, 0, hop_step)
        τ = _div_total_rate(e, spec)
        k = length(spec.rx_idxs) == 1 ? 1 :
            draw_categorical(noise, spec.rates, entity_id, 0, hop_step)
        @inbounds return (τ, _dest_to_int(spec.dest_idxs[k]), spec.rx_idxs[k])
    elseif pol === :competing
        best_τ = Inf
        best_k = 1
        @inbounds for k in eachindex(spec.dists)
            τk = _draw_dwell_fast(noise, spec.dists[k], entity_id, k, hop_step)
            if τk < best_τ
                best_τ = τk
                best_k = k
            end
        end
        @inbounds return (best_τ, _dest_to_int(spec.dest_idxs[best_k]), spec.rx_idxs[best_k])
    elseif pol === :branching
        k = draw_categorical(noise, spec.branch_probs, entity_id, 0, hop_step)
        τ = @inbounds _draw_dwell_fast(noise, spec.branch_dists[k], entity_id, 0, hop_step)
        @inbounds return (τ, _dest_to_int(spec.branch_dest_idxs[k]), spec.branch_rx_idxs[k])
    elseif pol === :composite
        k_int = draw_categorical(noise, spec.branch_probs, entity_id, 0, hop_step)
        τ_int = @inbounds _draw_dwell_fast(noise, spec.branch_dists[k_int], entity_id, 0, hop_step)
        best_τ = τ_int
        best_dest = @inbounds _dest_to_int(spec.branch_dest_idxs[k_int])
        best_rx = @inbounds spec.branch_rx_idxs[k_int]
        @inbounds for e in eachindex(spec.ext_dists)
            τe = _draw_dwell_fast(noise, spec.ext_dists[e], entity_id, 1000 + e, hop_step)
            if τe < best_τ
                best_τ = τe
                best_dest = _dest_to_int(spec.ext_dest_idxs[e])
                best_rx = spec.ext_rx_idxs[e]
            end
        end
        return (best_τ, best_dest, best_rx)
    else
        error("Unknown autonomous exit policy `:$pol`.")
    end
end

"""
    sample_autonomous_hop(noise::AbstractSellkeNoise, spec::CompiledAutonomousExit,
                          entity_id::UInt64, hop_step::Int) -> (τ::Float64, dest::Union{Int,Nothing}, rx_idx::Int)

Single source of truth for sampling one autonomous compartment sojourn and exit
destination. Used identically by both `SellkeFinalSize` and `SellkeIndividual`.
"""
@inline function sample_autonomous_hop(noise::AbstractSellkeNoise, spec::CompiledAutonomousExit,
                                       entity_id::UInt64, hop_step::Int)
    τ, d_int, rx = _sample_autonomous_hop_int(noise, spec, entity_id, hop_step)
    return (τ, d_int == 0 ? nothing : d_int, rx)
end

"""
    _sample_autonomous_hop_at(noise, spec, entity_id, hop_step, t_enter) -> (τ, dest_int, rx_idx)

Enabling-time-aware autonomous hop sampler: delegates to the zero-overhead static
`_sample_autonomous_hop_int` when `!spec.has_time_dep`, and otherwise evaluates
time-dependent `~ Dist(t)` specifications at compartment entry time `t_enter`.
"""
@inline function _sample_autonomous_hop_at(noise::AbstractSellkeNoise, spec::CompiledAutonomousExit,
                                           entity_id::UInt64, hop_step::Int,
                                           t_enter::Float64)::Tuple{Float64, Int, Int}
    if !spec.has_time_dep
        return _sample_autonomous_hop_int(noise, spec, entity_id, hop_step)
    end
    pol = spec.policy
    if pol === :competing
        best_τ = Inf
        best_k = 1
        @inbounds for k in eachindex(spec.dists)
            dk = spec.dist_time_dep[k] ? _eval_dist_at(spec.dist_fns[k], spec.p_sym, t_enter, true) : spec.dists[k]
            τk = _draw_dwell_fast(noise, dk, entity_id, k, hop_step)
            if τk < best_τ
                best_τ = τk
                best_k = k
            end
        end
        @inbounds return (best_τ, _dest_to_int(spec.dest_idxs[best_k]), spec.rx_idxs[best_k])
    elseif pol === :composite
        k_int = draw_categorical(noise, spec.branch_probs, entity_id, 0, hop_step)
        τ_int = @inbounds _draw_dwell_fast(noise, spec.branch_dists[k_int], entity_id, 0, hop_step)
        best_τ = τ_int
        best_dest = @inbounds _dest_to_int(spec.branch_dest_idxs[k_int])
        best_rx = @inbounds spec.branch_rx_idxs[k_int]
        @inbounds for e in eachindex(spec.ext_dists)
            de = spec.ext_time_dep[e] ? _eval_dist_at(spec.ext_dist_fns[e], spec.p_sym, t_enter, true) : spec.ext_dists[e]
            τe = _draw_dwell_fast(noise, de, entity_id, 1000 + e, hop_step)
            if τe < best_τ
                best_τ = τe
                best_dest = _dest_to_int(spec.ext_dest_idxs[e])
                best_rx = spec.ext_rx_idxs[e]
            end
        end
        return (best_τ, best_dest, best_rx)
    else
        return _sample_autonomous_hop_int(noise, spec, entity_id, hop_step)
    end
end

"""
    carry_conditional_residual(d_old, d_new, elapsed_age, old_total_dwell) -> Float64

Exact quantile-carry mapping (`CompetingClocks.jl`-style) for an in-flight autonomous clock
whose dwell distribution shifts mid-sojourn from `d_old` to `d_new` at `elapsed_age = a >= 0`
(with `old_total_dwell = τ_old >= a`).

Preserves the conditional survival quantile `S_new(τ_new) / S_new(a) = S_old(τ_old) / S_old(a)`
in log-survival space (`E_rem = logccdf(d_old, a) - logccdf(d_old, τ_old)`), returning the
updated total sojourn `τ_new >= a`:
- Exact identity (`τ_new == τ_old`) when `d_new == d_old`.
- Exact memoryless rate rescaling `(γ_old / γ_new) * (τ_old - a)` for `Exponential`.
- Exact deterministic cutoff `max(a, d_new.value)` when `d_new isa Dirac`.
"""
function carry_conditional_residual(d_old::UnivariateDistribution, d_new::UnivariateDistribution,
                                    elapsed_age::Real, old_total_dwell::Real;
                                    u_carry::Union{Nothing, Real} = nothing)::Float64
    a = Float64(elapsed_age)
    τ_old = Float64(old_total_dwell)
    (isfinite(a) && a >= 0.0) || throw(DomainError(a, "elapsed_age must be finite and >= 0."))
    (!isnan(τ_old) && τ_old >= a) ||
        throw(DomainError(τ_old, "old_total_dwell ($τ_old) must be non-NaN and >= elapsed_age ($a)."))
    if τ_old == a
        return a
    end
    # R27-M3: Treat degenerate LogNormal(μ, 0) identically to Dirac(exp(μ))
    if d_old isa LogNormal && Float64(d_old.σ) == 0.0
        d_old = Dirac(exp(Float64(d_old.μ)))
    end
    if d_new isa LogNormal && Float64(d_new.σ) == 0.0
        d_new = Dirac(exp(Float64(d_new.μ)))
    end
    if d_new == d_old
        return τ_old
    end
    if d_new isa Dirac
        dv = _validate_nonneg_dwell(Float64(d_new.value), d_new)
        return max(a, dv)
    end
    if d_old isa Dirac || _prob_at_inf(d_old) >= 1.0
        dv_old = d_old isa Dirac ? Float64(d_old.value) : Inf
        if dv_old <= a || dv_old <= 0.0
            return a
        end
        # Use randomized quantile `u_carry` when supplied (exact conditional draw); else elapsed fraction
        u_rem = if u_carry !== nothing
            clamp(Float64(u_carry), 1e-15, 1.0 - 1e-15)
        elseif isinf(dv_old)
            1.0 - 1e-15
        else
            clamp((dv_old - a) / dv_old, 1e-15, 1.0 - 1e-15)
        end
        e_rem = -log(u_rem)
        if d_new isa Exponential
            return a + Float64(Distributions.scale(d_new)) * e_rem
        end
        lc_new_a = _safe_logccdf(d_new, a)
        if !isfinite(lc_new_a)
            return a >= Float64(Distributions.maximum(d_new)) ? a : max(a, τ_old)
        end
        τ_new = _inv_logccdf_safe(d_new, lc_new_a - e_rem)
        return max(a, τ_new)
    end
    # Snap 1-ULP floating-point drift on τ_old (e.g. from t_birth + τ - t_birth) to nearby atoms of d_old
    τ_eff_old = τ_old
    p_atom_old = _dist_has_atoms(d_old) ? _atom_prob_comp(d_old, τ_eff_old) : 0.0
    if _dist_has_atoms(d_old) && p_atom_old == 0.0 && isfinite(τ_eff_old)
        tol_at = 16.0 * eps(max(1.0, abs(τ_eff_old)))
        t_snapped = _snap_atom_t(d_old, τ_eff_old, tol_at)
        if t_snapped != τ_eff_old
            τ_eff_old = t_snapped
            p_atom_old = _atom_prob_comp(d_old, τ_eff_old)
        end
    end
    if d_old isa DiscreteUnivariateDistribution || p_atom_old > 0.0
        # Compute conditional survival in log-space to avoid underflow in far tails (e.g., Poisson(1) at age 180)
        lc_old_a = _safe_logccdf(d_old, a)
        if !isfinite(lc_old_a)
            return max(a, τ_eff_old)
        end
        lc_after = _safe_logccdf(d_old, τ_eff_old)
        lp_atom = p_atom_old > 0.0 ? log(p_atom_old) :
                  (d_old isa DiscreteUnivariateDistribution ? Float64(Distributions.logpdf(d_old, τ_eff_old)) : -Inf)
        u_w = u_carry === nothing ? 0.5 : clamp(Float64(u_carry), 1e-12, 1.0 - 1e-12)
        lc_atom_w = isfinite(lp_atom) ? (log(u_w) + lp_atom) : -Inf
        lc_mid = if isfinite(lc_after) && isfinite(lc_atom_w)
            m = max(lc_after, lc_atom_w)
            min(lc_old_a, m + log1p(exp(min(lc_after, lc_atom_w) - m)))
        elseif isfinite(lc_after)
            min(lc_old_a, lc_after)
        elseif isfinite(lc_atom_w)
            min(lc_old_a, lc_atom_w)
        else
            return max(a, τ_eff_old)
        end
        e_rem = max(0.0, lc_old_a - lc_mid)
        if d_new isa Exponential
            return a + Float64(Distributions.scale(d_new)) * e_rem
        end
        lc_new_a = _safe_logccdf(d_new, a)
        if !isfinite(lc_new_a)
            return a >= Float64(Distributions.maximum(d_new)) ? a : max(a, τ_eff_old)
        end
        τ_new = _inv_logccdf_safe(d_new, lc_new_a - e_rem)
        return max(a, τ_new)
    end
    # General continuous / exponential old -> new
    # R25-M27: Scaled memoryless rescaling for Exponential -> Exponential avoids tiny rem/scale_old underflow
    if d_old isa Exponential && d_new isa Exponential
        rem_old = max(0.0, τ_old - a)
        rem_old == 0.0 && return a
        s_old = Float64(Distributions.scale(d_old))
        s_new = Float64(Distributions.scale(d_new))
        (isinf(s_new) && s_new > 0.0 && isfinite(s_old) && s_old > 0.0) && return Inf
        (isfinite(s_old) && s_old > 0.0 && isfinite(s_new)) || return max(a, τ_old)
        mr, er = frexp(rem_old); mn, en = frexp(s_new); mo, eo = frexp(s_old)
        return a + ldexp((mr * mn) / mo, er + en - eo)
    end
    lc_old_a = _safe_logccdf(d_old, a)
    lc_old_t = _safe_logccdf(d_old, τ_old)
    if !isfinite(lc_old_a)
        return max(a, τ_old)
    end
    if !isfinite(lc_old_t)
        # Genuine zero survival at τ_old (quantile = 1): map to upper support of d_new
        hi_new = try Float64(Distributions.maximum(d_new)) catch; Inf end
        return max(a, hi_new)
    end
    e_rem = max(0.0, lc_old_a - lc_old_t)
    if d_new isa Exponential
        return a + Float64(Distributions.scale(d_new)) * e_rem
    end
    lc_new_a = _safe_logccdf(d_new, a)
    if !isfinite(lc_new_a)
        # If elapsed age already exceeds finite upper support of d_new, exit immediately at age a
        return a >= Float64(Distributions.maximum(d_new)) ? a : max(a, τ_old)
    end
    τ_new = _inv_logccdf_safe(d_new, lc_new_a - e_rem)
    return max(a, τ_new)
end

@inline function _safe_midpoint(lo::Float64, hi::Float64)::Float64
    diff = hi - lo
    return isfinite(diff) ? (lo + 0.5 * diff) : (0.5 * lo + 0.5 * hi)
end

function _bracket_logccdf_root(d::UnivariateDistribution, target_lc::Float64)::Float64
    d_min = try Float64(Distributions.minimum(d)) catch; -Inf end
    target_lc >= 0.0 && return d_min
    cap = _dist_upper_cap(d)
    if isfinite(d_min) && isfinite(cap)
        if d_min >= cap
            return d_min
        end
        lo = d_min
        hi = cap
        bracketed = (_safe_logccdf(d, hi) <= target_lc)
        if !bracketed
            return cap
        end
    else
        scale0 = max(floatmin(Float64), _dist_scale_hint(d))
        if isfinite(d_min)
            lo = d_min
        else
            lo = isfinite(cap) ? min(0.0, cap) : 0.0
            step_lo = scale0
            for _ in 1:1100
                _safe_logccdf(d, lo) > target_lc && break
                if lo <= -floatmax(Float64) * 0.5
                    return -floatmax(Float64)
                end
                lo = max(-floatmax(Float64), lo - step_lo)
                step_lo = min(floatmax(Float64) * 0.25, step_lo * 2.0)
            end
        end
        hi = if isfinite(cap)
            cap
        else
            lo + scale0 == lo ? max(lo + eps(abs(lo)) * 16.0, scale0) : (lo + scale0)
        end
        bracketed = false
        step_hi = scale0
        for _ in 1:1100
            lc_hi = _safe_logccdf(d, hi)
            if lc_hi <= target_lc || hi >= cap
                bracketed = (lc_hi <= target_lc) || isfinite(cap)
                break
            end
            lo = hi
            if !isfinite(cap) && hi >= floatmax(Float64) * 0.5
                return _safe_logccdf(d, floatmax(Float64)) > target_lc ? Inf : floatmax(Float64)
            end
            step_hi = min(floatmax(Float64) * 0.25, max(step_hi * 2.0, abs(hi)))
            hi = min(cap, hi + step_hi)
        end
        if !bracketed
            return isfinite(cap) ? cap : (_safe_logccdf(d, floatmax(Float64)) > target_lc ? Inf : NaN)
        end
    end
    for _ in 1:120
        mid = _safe_midpoint(lo, hi)
        if mid == lo || mid == hi || (hi - lo) <= 1e-13 * abs(mid)
            break
        end
        lc_m = _safe_logccdf(d, mid)
        if lc_m > target_lc
            lo = mid
        else
            hi = mid
        end
    end
    return _safe_midpoint(lo, hi)
end

function _inv_logccdf_safe(d::UnivariateDistribution, target_lc::Float64)::Float64
    if d isa Dirac
        return Float64(d.value)
    elseif d isa LogNormal && Float64(d.σ) == 0.0
        return exp(Float64(d.μ))
    elseif d isa Exponential
        return -Float64(Distributions.scale(d)) * target_lc
    elseif d isa Weibull
        e_w = -target_lc
        θ_w = Float64(Distributions.scale(d))
        (e_w <= 0.0 || θ_w == 0.0) && return 0.0
        return exp(log(θ_w) + log(e_w) / Float64(Distributions.shape(d)))
    elseif d isa Distributions.Censored
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        val = _inv_logccdf_safe(d.uncensored, target_lc)
        return isfinite(val) ? clamp(val, lo, hi) : (isfinite(hi) ? hi : val)
    elseif d isa Distributions.Truncated
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        tp = _trunc_total_mass(d)
        # Check bounded discrete log-PMF FIRST (before lc_lo early-return)
        if isfinite(hi) && tp <= 1e-12
            ok_bd, k_lo_bd, k_hi_bd = _bounded_discrete_trunc_bounds(d)
            if ok_bd
                return _bounded_discrete_trunc_inv_logccdf(d, target_lc, k_lo_bd, k_hi_bd)
            end
        end
        lc_lo = isfinite(lo) ? _safe_logsurv_inclusive(d.untruncated, lo) : 0.0
        if !isfinite(hi) && isfinite(lc_lo)
            val = _inv_logccdf_safe(d.untruncated, lc_lo + target_lc)
            if isfinite(val)
                return max(lo, val)
            end
        elseif isfinite(hi) && isfinite(lc_lo)
            lc_hi = _safe_logccdf(d.untruncated, hi)
            if isfinite(lc_hi) && lc_hi >= lc_lo
                ok_bd, k_lo_bd, k_hi_bd = _bounded_discrete_trunc_bounds(d)
                if ok_bd
                    return _bounded_discrete_trunc_inv_logccdf(d, target_lc, k_lo_bd, k_hi_bd)
                end
                # Deep left-tail truncation (e.g. truncated(Normal(50, 1), 0, 10)): invert in logcdf-space
                lf_hi = _safe_logcdf(d.untruncated, hi)
                lf_lo = isfinite(lo) ? _safe_logcdf_strict(d.untruncated, lo) : -Inf
                if isfinite(lf_hi)
                    t1 = lf_hi + log(-expm1(target_lc))
                    t2 = isfinite(lf_lo) ? (lf_lo + target_lc) : -Inf
                    target_lf = _log_add_exp_f64(t1, t2)
                    val_lf = try Float64(Distributions.invlogcdf(d.untruncated, target_lf)) catch; NaN end
                    if isfinite(val_lf)
                        return clamp(val_lf, lo, hi)
                    end
                end
            end
            l_tp = if tp > 1e-200
                log(tp)
            elseif isfinite(lc_hi) && lc_hi < lc_lo
                lc_lo + log(-expm1(lc_hi - lc_lo))
            else
                lc_lo
            end
            if isfinite(l_tp)
                target_untrunc = if isfinite(lc_hi)
                    a_t = l_tp + target_lc
                    b_t = lc_hi
                    m_t = max(a_t, b_t)
                    m_t + log1p(exp(min(a_t, b_t) - m_t))
                else
                    l_tp + target_lc
                end
                if target_untrunc <= 0.0
                    val = _inv_logccdf_safe(d.untruncated, target_untrunc)
                    if isfinite(val)
                        return clamp(val, lo, hi)
                    end
                end
            end
        end
    elseif d isa Distributions.LocationScale
        μ_ls = Float64(d.μ)
        σ_ls = Float64(d.σ)
        if σ_ls > 0.0
            val_sub = _inv_logccdf_safe(d.ρ, target_lc)
            isfinite(val_sub) && return μ_ls + σ_ls * val_sub
        elseif σ_ls == 0.0
            return μ_ls
        end
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        order = sortperm(xs; rev = true)
        target_s = exp(target_lc)
        acc = 0.0
        last_pos = Float64(xs[order[end]])
        for idx in order
            pi = Float64(ps[idx])
            pi > 0.0 || continue
            xi = Float64(xs[idx])
            last_pos = xi
            acc += pi
            if acc > target_s
                return xi
            end
        end
        return last_pos
    elseif _is_integer_lattice_dist(d)
        # Generalized discrete inverse returning exact integer support satisfying S(k) <= exp(target_lc) < S(k - 1)
        min_k = try Float64(Distributions.minimum(d)) catch; -Inf end
        max_k = try Float64(Distributions.maximum(d)) catch; Inf end
        val = try
            Float64(Distributions.invlogccdf(d, target_lc))
        catch
            NaN
        end
        if !isfinite(val)
            val = _bracket_logccdf_root(d, target_lc)
        end
        if !isfinite(val)
            s_t = exp(target_lc)
            val = try Float64(Distributions.quantile(d, clamp(1.0 - s_t, 0.0, prevfloat(1.0)))) catch; NaN end
        end
        if isfinite(val)
            val = round(val)
            isfinite(min_k) && (val = max(min_k, val))
            isfinite(max_k) && (val = min(max_k, val))
            while (!isfinite(min_k) || val > min_k) && (val - 1.0 < val) && _safe_logccdf(d, val - 1.0) <= target_lc
                val -= 1.0
            end
            while (!isfinite(max_k) || val < max_k) && (val + 1.0 > val) && _safe_logccdf(d, val) > target_lc
                val += 1.0
            end
            if isfinite(val) && _dist_has_atoms(d)
                tol_v = abs(val) > 0.0 ? max(1e-11 * abs(val), 64.0 * eps(abs(val))) : 1e-15
                v_snap = _snap_atom_t(d, val, tol_v)
                v_snap != val && (val = v_snap)
            end
            return val
        end
    end
    cap = _dist_upper_cap(d)
    val = try
        Float64(Distributions.invlogccdf(d, target_lc))
    catch
        NaN
    end
    need_bisect = !isfinite(val)
    if !need_bisect && isfinite(cap) && (val >= cap || d isa Distributions.Truncated) && target_lc > -700.0
        lc_chk = _safe_logccdf(d, val)
        if !isfinite(lc_chk) || abs(lc_chk - target_lc) > 1e-5 * max(1.0, abs(target_lc))
            need_bisect = true
        end
    end
    if need_bisect
        val = _bracket_logccdf_root(d, target_lc)
    end
    if isfinite(val) && _dist_has_atoms(d)
        tol_v = abs(val) > 0.0 ? max(1e-11 * abs(val), 64.0 * eps(abs(val))) : 1e-15
        v_snap = _snap_atom_t(d, val, tol_v)
        if v_snap != val
            val = v_snap
        end
    end
    return val
end

# Right-continuous quantile `Q_d^+(q) = inf{x : F_d(x) > q}` needed for `LocationScale` with σ < 0
function _safe_quantile_right(d::UnivariateDistribution, q::Float64; logq::Float64 = NaN)::Float64
    if d isa LogNormal && Float64(d.σ) == 0.0
        return exp(Float64(d.μ))
    end
    qc = clamp(Float64(q), 0.0, 1.0)
    if qc >= 1.0
        return try Float64(Distributions.maximum(d)) catch; Inf end
    elseif !isfinite(logq) && qc <= 0.0
        v0 = try Float64(Distributions.minimum(d)) catch; -Inf end
        if _dist_has_atoms(d) && isfinite(v0) && _safe_cdf(d, v0) <= 0.0
            # Advance past zero-mass minimum if needed
            return _safe_quantile(d, nextfloat(0.0))
        end
        return v0
    end
    if d isa Dirac
        return Float64(d.value)
    elseif d isa Distributions.Censored
        return clamp(_safe_quantile_right(d.uncensored, qc; logq = logq), _bound_lo(d.lower), _bound_hi(d.upper))
    elseif d isa Distributions.LocationScale
        μ_ls = Float64(d.μ)
        σ_ls = Float64(d.σ)
        if σ_ls == 0.0
            return μ_ls
        elseif σ_ls > 0.0
            return μ_ls + σ_ls * _safe_quantile_right(d.ρ, qc; logq = logq)
        else
            u_back = isfinite(logq) ? -expm1(logq) : (1.0 - qc)
            e_back = isfinite(logq) ? -logq : NaN
            return μ_ls + σ_ls * _safe_quantile(d.ρ, u_back; e = e_back)
        end
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        order = sortperm(xs)
        acc = 0.0
        last_pos = Float64(xs[order[end]])
        for idx in order
            pi = Float64(ps[idx])
            pi > 0.0 || continue
            xi = Float64(xs[idx])
            last_pos = xi
            acc += pi
            if acc > qc
                return xi
            end
        end
        return last_pos
    elseif _is_integer_lattice_dist(d)
        max_k = try Float64(Distributions.maximum(d)) catch; Inf end
        k = if isfinite(logq) && logq < -1.0
            val_lc = try Float64(Distributions.invlogcdf(d, logq)) catch; NaN end
            isfinite(val_lc) ? round(val_lc) : _safe_quantile(d, qc)
        else
            _safe_quantile(d, qc)
        end
        while isfinite(k) && (!isfinite(max_k) || k < max_k) && (k + 1.0 > k)
            cond = if isfinite(logq)
                lc_k = if k >= Float64(typemax(Int) - 1024)
                    lcc_k = _safe_logccdf(d, k)
                    isfinite(lcc_k) ? (lcc_k < -0.5 ? log1p(-exp(lcc_k)) : log(-expm1(lcc_k))) : 0.0
                else
                    try Float64(Distributions.logcdf(d, k)) catch; -Inf end
                end
                lc_k <= logq
            else
                _safe_cdf(d, k) <= qc
            end
            cond || break
            k += 1.0
        end
        return k
    elseif !_dist_has_atoms(d)
        if isfinite(logq)
            val_lc = try Float64(Distributions.invlogcdf(d, logq)) catch; NaN end
            if isfinite(val_lc)
                return val_lc
            end
        end
        return _safe_quantile(d, qc)
    else
        # General atomic distribution (e.g. Truncated / MixtureModel with atoms): advance by 1 ULP above qc
        q_hi = nextfloat(qc)
        if q_hi < 1.0
            return _safe_quantile(d, q_hi)
        end
        return try Float64(Distributions.maximum(d)) catch; Inf end
    end
end

function _safe_quantile(d::UnivariateDistribution, u::Float64; e::Float64 = NaN)::Float64
    if d isa LogNormal && Float64(d.σ) == 0.0
        return exp(Float64(d.μ))
    end
    uc = clamp(Float64(u), 0.0, 1.0)
    if !isfinite(e) && uc <= 0.0
        v_min = try Float64(Distributions.minimum(d)) catch; -Inf end
        return v_min
    elseif !isfinite(e) && uc >= 1.0
        v_max = try Float64(Distributions.maximum(d)) catch; Inf end
        return v_max
    end
    e_use = isfinite(e) ? e : -log1p(-uc)
    if d isa Dirac
        return Float64(d.value)
    elseif d isa Exponential
        return Float64(Distributions.scale(d)) * e_use
    elseif d isa Weibull
        θ_w = Float64(Distributions.scale(d))
        (e_use <= 0.0 || θ_w == 0.0) && return 0.0
        return exp(log(θ_w) + log(e_use) / Float64(Distributions.shape(d)))
    elseif d isa Distributions.Censored
        return clamp(_safe_quantile(d.uncensored, uc; e = e_use), _bound_lo(d.lower), _bound_hi(d.upper))
    elseif d isa Distributions.LocationScale
        μ_ls = Float64(d.μ)
        σ_ls = Float64(d.σ)
        if σ_ls == 0.0
            return μ_ls
        elseif σ_ls > 0.0
            return μ_ls + σ_ls * _safe_quantile(d.ρ, uc; e = e_use)
        else
            # For Y = μ + σ X with σ < 0, Q_Y(u) = μ + σ * Q_X^+(1 - u) = μ + σ * Q_X^+(exp(-e))
            q_flip = isfinite(e) ? exp(-e_use) : clamp(1.0 - uc, 0.0, 1.0)
            return μ_ls + σ_ls * _safe_quantile_right(d.ρ, q_flip; logq = isfinite(e) ? -e_use : NaN)
        end
    elseif d isa Distributions.Truncated
        if Float64(d.tp) <= 1e-12 || Float64(d.lcdf) >= 1.0 - 1e-12 ||
           d.untruncated isa DiscreteUnivariateDistribution ||
           d.untruncated isa Distributions.MixtureModel ||
           d.untruncated isa Distributions.Censored ||
           d.untruncated isa Distributions.LocationScale ||
           d.untruncated isa Distributions.Truncated
            return _inv_logccdf_safe(d, -e_use)
        end
        qval = try Float64(Distributions.quantile(d, uc)) catch; NaN end
        return isfinite(qval) ? qval : _inv_logccdf_safe(d, -e_use)
    elseif d isa Distributions.MixtureModel
        if _dist_has_atoms(d)
            return _inv_logccdf_safe(d, -e_use)
        end
        qval = try Float64(Distributions.quantile(d, uc)) catch; NaN end
        return isfinite(qval) ? qval : _inv_logccdf_safe(d, -e_use)
    elseif d isa Distributions.DiscreteNonParametric
        return Float64(Distributions.quantile(d, uc))
    end
    if !(d isa DiscreteUnivariateDistribution)
        val_ilc = try Float64(Distributions.invlogccdf(d, -e_use)) catch; NaN end
        if isfinite(val_ilc)
            return val_ilc
        end
    end
    qval = try Float64(Distributions.quantile(d, uc)) catch; NaN end
    return isfinite(qval) ? qval : _inv_logccdf_safe(d, -e_use)
end

# ---------------------------------------------------------------------------
# Exact Conditional Residual & Euler–Lotka Age Sampling (ADR-006)
# ---------------------------------------------------------------------------

"""
    sample_conditional_residual(noise, d, age, lane, entity_id, sub_id, step) -> Float64

Exact conditional residual life `D - age | D > age` using tail-safe
`invlogccdf(d, logccdf(d, age) - E) - age` (ADR-006).
Throws `DomainError` if `P(D > age) == 0`.
"""
function sample_conditional_residual(noise::AbstractSellkeNoise, d::UnivariateDistribution, age::Float64,
                                     lane::UInt64, entity_id::UInt64, sub_id::Integer, step::Integer;
                                     inclusive::Bool = false,
                                     _allow_neg_age::Bool = false)::Float64
    (!_allow_neg_age && age < 0.0) && throw(DomainError(age, "Initial age must be non-negative."))
    if d isa Dirac
        tau = Float64(d.value)
        if inclusive
            age > tau && throw(DomainError(age, "Impossible initial age $age > Dirac($tau): P(D >= a) = 0."))
        else
            age >= tau && throw(DomainError(age, "Impossible initial age $age >= Dirac($tau): P(D > a) = 0."))
        end
        return tau - age
    end
    if d isa LogNormal && Float64(d.σ) == 0.0
        tau = exp(Float64(d.μ))
        if inclusive
            age > tau && throw(DomainError(age, "Impossible initial age $age > LogNormal($(d.μ), 0.0) atom $tau: P(D >= a) = 0."))
        else
            age >= tau && throw(DomainError(age, "Impossible initial age $age >= LogNormal($(d.μ), 0.0) atom $tau: P(D > a) = 0."))
        end
        return tau - age
    end
    if d isa Exponential
        if age < 0.0
            return draw_from_dist(noise, lane, d, entity_id, sub_id, step) - age
        end
        return draw_from_dist(noise, lane, d, entity_id, sub_id, step)
    end
    if d isa Weibull
        α_w = Float64(Distributions.shape(d))
        θ_w = Float64(Distributions.scale(d))
        if α_w == 1.0
            return sample_conditional_residual(noise, Exponential(θ_w), age, lane, entity_id, sub_id, step;
                                               inclusive = inclusive, _allow_neg_age = _allow_neg_age)
        elseif age > 0.0 && isfinite(α_w) && isfinite(θ_w) && θ_w > 0.0
            # R25-M28 / R26-M6 / R26-M7: Cancellation-free relative Weibull residual avoiding underflow & near-unity log cancellation
            e = draw_exp(noise, lane, entity_id, sub_id, step)
            e == 0.0 && return 0.0
            log_z = abs(age - θ_w) <= 0.25 * θ_w ? log1p((age - θ_w) / θ_w) : (log(age) - log(θ_w))
            log_H = α_w * log_z
            log_r = log(e) - log_H
            if log_r < -36.0
                return exp(log(age) + log_r - log(α_w))
            elseif log_r < 200.0
                r = exp(log_r)
                return age * expm1(log1p(r) / α_w)
            else
                return max(0.0, exp(log(θ_w) + log(e) / α_w) - age)
            end
        end
    end
    if d isa Distributions.Censored
        lo_c = _bound_lo(d.lower)
        hi_c = _bound_hi(d.upper)
        if isfinite(lo_c) && lo_c == hi_c
            if age < lo_c || (inclusive && age == lo_c)
                return lo_c - age
            end
            cmp_str = inclusive ? ">=" : ">"
            throw(DomainError(age, "Impossible initial age $age for distribution $d: P(D $cmp_str a) = 0."))
        end
        if age > hi_c || (!inclusive && age >= hi_c)
            cmp_str = inclusive ? ">=" : ">"
            throw(DomainError(age, "Impossible initial age $age for distribution $d: P(D $cmp_str a) = 0."))
        end
        if isfinite(hi_c) && age == hi_c && inclusive
            if isfinite(_safe_logsurv_inclusive(d.uncensored, hi_c))
                return 0.0
            end
            throw(DomainError(age, "Impossible initial age $age for distribution $d: P(D >= a) = 0."))
        end
        if age < lo_c || (inclusive && age == lo_c)
            x_c = draw_from_dist(noise, lane, d, entity_id, sub_id, step)
            return max(0.0, x_c - age)
        end
        # Exact identity for Censored(u, lo, hi) with lo <= age < hi (strict at lo, or any inclusive at age > lo):
        # {clamp(X, lo, hi) > age} <=> {X > age}, and clamp(X, lo, hi) - age == min(X - age, hi - age).
        res_u = sample_conditional_residual(noise, d.uncensored, age, lane, entity_id, sub_id, step;
                                            inclusive = inclusive, _allow_neg_age = _allow_neg_age)
        return isfinite(hi_c) ? min(res_u, max(0.0, hi_c - age)) : res_u
    end
    if d isa Distributions.Truncated
        lo_t = _bound_lo(d.lower)
        hi_t = _bound_hi(d.upper)
        if age > hi_t || (!inclusive && age >= hi_t)
            cmp_str = inclusive ? ">=" : ">"
            throw(DomainError(age, "Impossible initial age $age for distribution $d: P(D $cmp_str a) = 0."))
        end
        if isinf(hi_t)
            # Lower-truncated only: exact reduction to d.untruncated!
            if age < lo_t || (inclusive && age == lo_t)
                if isfinite(lo_t)
                    res_lo = sample_conditional_residual(noise, d.untruncated, lo_t, lane, entity_id, sub_id, step;
                                                         inclusive = true, _allow_neg_age = true)
                    return max(0.0, (lo_t - age) + res_lo)
                else
                    x_u = draw_from_dist(noise, lane, d.untruncated, entity_id, sub_id, step)
                    return max(0.0, x_u - age)
                end
            else
                return sample_conditional_residual(noise, d.untruncated, age, lane, entity_id, sub_id, step;
                                                   inclusive = inclusive, _allow_neg_age = _allow_neg_age)
            end
        end
    end
    d_min = try Float64(Distributions.minimum(d)) catch; -Inf end
    if age == 0.0 && d_min >= 0.0 && (inclusive || (d isa ContinuousUnivariateDistribution && _atom_prob_comp(d, 0.0) == 0.0))
        return draw_from_dist(noise, lane, d, entity_id, sub_id, step)
    end
    if d isa Distributions.MixtureModel
        ps = Distributions.probs(d)
        cs = Distributions.components(d)
        n_c = length(cs)
        lws = Vector{Float64}(undef, n_c)
        max_lw = -Inf
        @inbounds for i in 1:n_c
            pi = Float64(ps[i])
            if pi <= 0.0
                lws[i] = -Inf
                continue
            end
            ci = cs[i]
            lc_i = if inclusive && _dist_has_atoms(ci)
                _safe_logsurv_inclusive(ci, age)
            else
                _safe_logccdf(ci, age)
            end
            lw = isfinite(lc_i) ? (log(pi) + lc_i) : -Inf
            lws[i] = lw
            lw > max_lw && (max_lw = lw)
        end
        if !isfinite(max_lw)
            cmp_str = inclusive ? ">=" : ">"
            throw(DomainError(age, "Impossible initial age $age for distribution $d: P(D $cmp_str a) = 0."))
        end
        ws = Float64[isfinite(lws[i]) ? exp(lws[i] - max_lw) : 0.0 for i in 1:n_c]
        tot_w = sum(ws)
        u_mix = draw_uniform(noise, lane, entity_id, sub_id, step)
        acc = 0.0
        k_pick = n_c
        for i in 1:n_c
            ws[i] > 0.0 || continue
            k_pick = i
            acc += ws[i]
            if acc >= u_mix * tot_w
                break
            end
        end
        return sample_conditional_residual(noise, cs[k_pick], age, lane, entity_id, sub_id + 10_000 * k_pick, step;
                                           inclusive = inclusive, _allow_neg_age = _allow_neg_age)
    end
    if d isa Distributions.Truncated{<:DiscreteUnivariateDistribution} && !_is_integer_lattice_dist(d)
        lo_t = _bound_lo(d.lower)
        hi_t = _bound_hi(d.upper)
        # Note: isinf(hi_t) was already handled above, so hi_t is finite here.
        sub_atoms = Float64[]
        _collect_discrete_atoms!(sub_atoms, UnivariateDistribution[d], hi_t, max(lo_t, age))
        sort!(sub_atoms)
        unique!(sub_atoms)
        u_draw = draw_uniform(noise, lane, entity_id, sub_id, step)
        cand_x = Float64[]
        cand_lp = Float64[]
        max_lp = -Inf
        for xi in sub_atoms
            if xi >= lo_t && xi <= hi_t && (inclusive ? xi >= age : xi > age)
                lpi = _log_atom_prob_comp(d, xi)
                if isfinite(lpi)
                    push!(cand_x, xi)
                    push!(cand_lp, lpi)
                    lpi > max_lp && (max_lp = lpi)
                end
            end
        end
        cmp_str = inclusive ? ">=" : ">"
        isfinite(max_lp) || throw(DomainError(age, "Impossible initial age $age for distribution $d: P(D $cmp_str a) = 0."))
        cand_w = Float64[exp(lpi - max_lp) for lpi in cand_lp]
        tot_w = sum(cand_w)
        thresh = u_draw * tot_w
        acc = 0.0
        last_x = cand_x[end]
        for i in eachindex(cand_x)
            last_x = cand_x[i]
            acc += cand_w[i]
            if acc >= thresh
                return max(0.0, last_x - age)
            end
        end
        return max(0.0, last_x - age)
    end
    if d isa Distributions.LocationScale
        μ_ls = Float64(d.μ)
        σ_ls = Float64(d.σ)
        if σ_ls == 0.0
            if (inclusive ? age > μ_ls : age >= μ_ls)
                cmp_str = inclusive ? ">=" : ">"
                throw(DomainError(age, "Impossible initial age $age for distribution $d: P(D $cmp_str a) = 0."))
            end
            return max(0.0, μ_ls - age)
        elseif σ_ls < 0.0
            lc_surv = inclusive ? _safe_logsurv_inclusive(d, age) : _safe_logccdf(d, age)
            if !isfinite(lc_surv)
                cmp_str = inclusive ? ">=" : ">"
                throw(DomainError(age, "Impossible initial age $age for distribution $d: P(D $cmp_str a) = 0."))
            end
            u_draw = draw_uniform(noise, lane, entity_id, sub_id, step)
            target_lcdf = lc_surv + log(clamp(u_draw, nextfloat(0.0), prevfloat(1.0)))
            p_sub = exp(target_lcdf)
            val_sub = if target_lcdf > -0.6931471805599453
                _safe_quantile(d.ρ, clamp(p_sub, nextfloat(0.0), prevfloat(1.0)); e = -log(-expm1(target_lcdf)))
            elseif p_sub > 0.0 && !_dist_has_atoms(d.ρ)
                val_lc = try Float64(Distributions.invlogcdf(d.ρ, target_lcdf)) catch; NaN end
                isfinite(val_lc) ? val_lc : _safe_quantile(d.ρ, clamp(p_sub, nextfloat(0.0), prevfloat(1.0)))
            else
                _safe_quantile_right(d.ρ, clamp(p_sub, 0.0, prevfloat(1.0)); logq = target_lcdf)
            end
            return max(0.0, μ_ls + σ_ls * val_sub - age)
        else
            age_sub = _affine_inv_snap(age, μ_ls, σ_ls, d.ρ)
            lo_sub = try Float64(Distributions.minimum(d.ρ)) catch; -Inf end
            if age_sub < lo_sub || (inclusive && age_sub <= lo_sub)
                val_sub = _draw_from_dist_unvalidated(noise, lane, d.ρ, entity_id, sub_id, step)
                return max(0.0, μ_ls + σ_ls * val_sub - age)
            end
            return σ_ls * sample_conditional_residual(noise, d.ρ, age_sub, lane, entity_id, sub_id, step;
                                                      inclusive = inclusive, _allow_neg_age = true)
        end
    end
    if d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        u_draw = draw_uniform(noise, lane, entity_id, sub_id, step)
        tot_p = 0.0
        @inbounds for i in eachindex(xs)
            xi = Float64(xs[i])
            if (inclusive ? xi >= age : xi > age)
                tot_p += Float64(ps[i])
            end
        end
        cmp_str = inclusive ? ">=" : ">"
        tot_p > 0.0 || throw(DomainError(age, "Impossible initial age $age for distribution $d: P(D $cmp_str a) = 0."))
        thresh = u_draw * tot_p
        acc = 0.0
        last_x = age
        @inbounds for i in eachindex(xs)
            xi = Float64(xs[i])
            if (inclusive ? xi >= age : xi > age)
                pi = Float64(ps[i])
                if pi > 0.0
                    last_x = xi
                    acc += pi
                    if acc >= thresh
                        return max(0.0, xi - age)
                    end
                end
            end
        end
        return max(0.0, last_x - age)
    end
    if inclusive && _dist_has_atoms(d) && !(d isa DiscreteUnivariateDistribution)
        p_eq = _atom_prob_comp(d, age)
        lc_gt = _safe_logccdf(d, age)
        if p_eq > 0.0
            if !isfinite(lc_gt)
                return 0.0
            end
            lp_eq = log(p_eq)
            m = max(lc_gt, lp_eq)
            lc_ge = m + log1p(exp(min(lc_gt, lp_eq) - m))
            p_zero = clamp(exp(lp_eq - lc_ge), 0.0, 1.0)
            u_tie = draw_uniform(noise, lane, entity_id, sub_id + 50_000, step)
            if u_tie < p_zero
                return 0.0
            end
        elseif !isfinite(lc_gt)
            throw(DomainError(age, "Impossible initial age $age for distribution $d: P(D >= a) = 0."))
        end
    end
    lc_a = if inclusive && d isa DiscreteUnivariateDistribution
        _safe_logsurv_inclusive(d, age)
    else
        _safe_logccdf(d, age)
    end
    if !isfinite(lc_a)
        cmp_str = inclusive ? ">=" : ">"
        throw(DomainError(age, "Impossible initial age $age for distribution $d: P(D $cmp_str a) = 0."))
    end
    e = draw_exp(noise, lane, entity_id, sub_id, step)
    target_lc = lc_a - e
    if d isa DiscreteUnivariateDistribution
        k_min = inclusive ? ceil(age) : (floor(age) + 1.0)
        val = try
            Float64(Distributions.invlogccdf(d, target_lc))
        catch
            NaN
        end
        if !isfinite(val)
            val = _bracket_logccdf_root(d, target_lc)
        end
        if !isfinite(val)
            s_target = exp(target_lc)
            val = Float64(Distributions.quantile(d, clamp(1.0 - s_target, 0.0, prevfloat(1.0))))
        end
        val = max(k_min, round(val))
        # Guard against Float64 ulp >= 1.0 (val >= 2^53) where val ± 1.0 == val!
        while val > k_min && (val - 1.0 < val) && _safe_logccdf(d, val - 1.0) <= target_lc
            val -= 1.0
        end
        while (val + 1.0 > val) && _safe_logccdf(d, val) > target_lc
            val += 1.0
        end
        return max(0.0, val - age)
    end
    val = _inv_logccdf_safe(d, target_lc)
    if isfinite(val)
        return max(0.0, val - age)
    end
    s_target = exp(target_lc)
    val = Float64(Distributions.quantile(d, clamp(1.0 - s_target, 0.0, prevfloat(1.0))))
    return max(0.0, val - age)
end

function _dist_has_finite_mass_strict(d::UnivariateDistribution)::Bool
    if d isa Dirac
        return isfinite(Float64(d.value))
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        @inbounds for i in eachindex(xs)
            if Float64(ps[i]) > 0.0 && isfinite(Float64(xs[i]))
                return true
            end
        end
        return false
    end
    lo = try Float64(Distributions.minimum(d)) catch; 0.0 end
    (!isnan(lo) && lo < Inf) || return false
    c = try Float64(Distributions.cdf(d, floatmax(Float64))) catch; NaN end
    return isnan(c) || c > 0.0
end

struct _AgeDensityTable{F}
    density_fn::F
    t_cap::Float64
    scale_hint::Float64
    knots::Vector{Float64}      # sorted finite breakpoints starting at 0.0
    has_inf_tail::Bool          # true when !isfinite(t_cap) (last panel is rational [knots[end], Inf))
    n_panels::Int
    panel_mass::Vector{Float64}
    cum::Vector{Float64}
    total_mass::Float64
end

const _AGE_TABLE_CACHE_LOCK = ReentrantLock()
const _AGE_TABLE_CACHE = Dict{Any, _AgeDensityTable}()

function _collect_dist_age_knots!(knots::Vector{Float64}, d::UnivariateDistribution, t_cap::Float64)
    cap_d = _dist_upper_cap(d)
    if isfinite(cap_d) && cap_d > 0.0 && cap_d < t_cap
        push!(knots, cap_d)
    end
    s_d = _dist_scale_hint(d)
    if isfinite(s_d) && s_d > 0.0 && s_d < t_cap
        push!(knots, s_d)
    end
    if d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        if length(xs) <= 64
            for x in xs
                xf = Float64(_primal_f64(x))
                if isfinite(xf) && xf > 0.0 && xf < t_cap
                    push!(knots, xf)
                end
            end
        end
    elseif d isa DiscreteUnivariateDistribution && !(d isa Dirac) && !(d isa Distributions.LocationScale)
        # Resolve exact integer jump discontinuities for moderate-scale count dwells (e.g. Poisson(5))
        if isfinite(s_d) && s_d <= 128.0
            k_hi = min(256, isfinite(t_cap) ? floor(Int, t_cap) : ceil(Int, max(24.0, 6.0 * s_d)))
            for k in 1:k_hi
                kf = Float64(k)
                kf < t_cap && push!(knots, kf)
            end
        end
    end
    return nothing
end

function _build_age_density_table(density_fn::Function, t_cap::Float64, scale_hint::Float64;
                                  extra_knots::Vector{Float64} = Float64[],
                                  uniform_panels::Int = 0)::_AgeDensityTable
    s_eff = (isfinite(scale_hint) && scale_hint > 0.0) ? scale_hint : 1.0
    if isfinite(t_cap) && t_cap <= 0.0
        throw(ArgumentError("Initial age density has zero or non-finite normalizing integral (0.0)."))
    end

    has_inf_tail = !isfinite(t_cap)
    max_extra = 0.0
    for ek in extra_knots
        if isfinite(ek) && ek > max_extra && (!isfinite(t_cap) || ek < t_cap)
            max_extra = ek
        end
    end
    # Adaptively cap finite geometric panels when survival hits zero/numerical floor,
    # avoiding integrating 1e-16 roundoff noise out to 2^40 * s_eff while still covering
    # genuine heavy tails (Pareto, LogNormal, etc.) cleanly.
    t_hi_fin = if isfinite(t_cap)
        t_cap
    else
        t_max_lim = max(s_eff * (2.0^40), max_extra > 0.0 ? 4.0 * max_extra : 0.0)
        d0 = max(Float64(density_fn(0.0)), Float64(density_fn(s_eff * 1e-6)), 1e-300)
        t_min_reach = max(64.0 * s_eff, max_extra > 0.0 ? 4.0 * max_extra : 0.0)
        tk_probe = max(s_eff, t_min_reach)
        while tk_probe < t_max_lim
            vp = Float64(density_fn(tk_probe))
            if !(isfinite(vp) && vp > 1e-14 * d0)
                # Confirm decay at 2x and 4x so narrow humps/bimodal densities aren't cut off
                vp2 = Float64(density_fn(2.0 * tk_probe))
                vp4 = Float64(density_fn(4.0 * tk_probe))
                if !(isfinite(vp2) && vp2 > 1e-14 * d0) && !(isfinite(vp4) && vp4 > 1e-14 * d0)
                    break
                end
            end
            tk_next = tk_probe * 4.0
            tk_next <= tk_probe && break
            tk_probe = min(t_max_lim, tk_next)
        end
        tk_probe
    end
    t_lo_seed = min(s_eff, t_hi_fin) * (2.0^-12)
    t_lo = (isfinite(t_lo_seed) && t_lo_seed > 0.0) ? t_lo_seed : 1e-12

    raw_knots = Float64[0.0, t_hi_fin]
    if uniform_panels > 1 && isfinite(t_hi_fin) && t_hi_fin > 0.0
        for j in 1:(uniform_panels - 1)
            push!(raw_knots, t_hi_fin * (Float64(j) / Float64(uniform_panels)))
        end
    end
    if t_lo < t_hi_fin
        ratio = 2.0
        span_log = log(t_hi_fin / t_lo)
        if isfinite(span_log) && span_log / log(ratio) > 80.0
            ratio = exp(span_log / 80.0)
        end
        tk = t_lo
        while tk < t_hi_fin * (1.0 - 1e-12)
            push!(raw_knots, tk)
            tk_next = tk * ratio
            tk_next <= tk && break
            tk = tk_next
        end
    end
    for ek in extra_knots
        if isfinite(ek) && ek > 0.0 && ek < t_hi_fin
            push!(raw_knots, ek)
        end
    end
    sort!(raw_knots)
    knots = Float64[raw_knots[1]]
    for k in 2:length(raw_knots)
        xk = raw_knots[k]
        if xk - knots[end] > 1e-13 * max(1e-300, xk)
            push!(knots, xk)
        elseif k == length(raw_knots) && xk > knots[end]
            knots[end] = xk
        end
    end

    n_fin_panels = length(knots) - 1
    # Only include the rational infinite tail panel when the tail density at knots[end] is genuinely positive
    if has_inf_tail
        d0_tail = max(Float64(density_fn(0.0)), Float64(density_fn(s_eff * 1e-6)), 1e-300)
        v_edge = Float64(density_fn(knots[end]))
        if !(isfinite(v_edge) && v_edge > 1e-14 * d0_tail)
            has_inf_tail = false
        end
    end
    n_panels = has_inf_tail ? (n_fin_panels + 1) : n_fin_panels
    panel_mass = Vector{Float64}(undef, n_panels)
    cum = Vector{Float64}(undef, n_panels + 1)
    cum[1] = 0.0

    for p in 1:n_fin_panels
        a_p = knots[p]
        b_p = knots[p + 1]
        span = b_p - a_p
        acc = 0.0
        @inbounds for i in eachindex(_GL32_NODES)
            t_val = a_p + span * _GL32_NODES[i]
            v = density_fn(t_val)
            if isfinite(v) && v > 0.0
                acc += _GL32_WEIGHTS[i] * v
            end
        end
        m_p = max(0.0, acc * span)
        panel_mass[p] = m_p
        cum[p + 1] = cum[p] + m_p
    end

    if has_inf_tail
        t_tail = knots[end]
        acc = 0.0
        @inbounds for i in eachindex(_GL32_NODES)
            u_val = _GL32_NODES[i]
            om = 1.0 - u_val
            t_val = t_tail + t_tail * u_val / om
            v = density_fn(t_val)
            if isfinite(v) && v > 0.0
                jac = t_tail / (om * om)
                term = v * jac
                isfinite(term) && (acc += _GL32_WEIGHTS[i] * term)
            end
        end
        m_tail = max(0.0, acc)
        panel_mass[n_panels] = m_tail
        cum[n_panels + 1] = cum[n_panels] + m_tail
    end

    total_mass = cum[end]
    (isfinite(total_mass) && total_mass > 0.0) ||
        throw(ArgumentError("Initial age density has zero or non-finite normalizing integral ($total_mass)."))
    return _AgeDensityTable(density_fn, t_cap, s_eff, knots, has_inf_tail, n_panels, panel_mass, cum, total_mass)
end

function _sample_from_age_table(noise::AbstractSellkeNoise, tbl::_AgeDensityTable,
                                entity_id::UInt64, sub_id::Integer)::Float64
    u_target = draw_uniform(noise, LANE_INIT, entity_id, sub_id, 1)
    target_mass = u_target * tbl.total_mass
    p_idx = clamp(searchsortedlast(tbl.cum, target_mass), 1, tbl.n_panels)
    rem_mass = target_mass - tbl.cum[p_idx]
    density_fn = tbl.density_fn

    if tbl.has_inf_tail && p_idx == tbl.n_panels
        t_tail = tbl.knots[end]
        function sub_cdf_tail(u_val::Float64)
            u_val <= 0.0 && return -rem_mass
            acc = 0.0
            @inbounds for i in eachindex(_GL32_NODES)
                x = u_val * _GL32_NODES[i]
                om = 1.0 - x
                t_val = t_tail + t_tail * x / om
                v = density_fn(t_val)
                if isfinite(v) && v > 0.0
                    term = v * (t_tail / (om * om))
                    isfinite(term) && (acc += _GL32_WEIGHTS[i] * term)
                end
            end
            return acc * u_val - rem_mass
        end
        u_hi = 1.0 - 1e-13
        u_star = if rem_mass <= 0.0
            0.0
        elseif rem_mass >= tbl.panel_mass[p_idx] || sub_cdf_tail(u_hi) <= 0.0
            u_hi
        else
            Roots.find_zero(sub_cdf_tail, (0.0, u_hi), Roots.Bisection(); xatol = 1e-13, xrtol = 1e-13)
        end
        return t_tail + t_tail * u_star / max(1e-13, 1.0 - u_star)
    end

    a_lo = tbl.knots[p_idx]
    a_hi = tbl.knots[p_idx + 1]
    function sub_cdf_fin(t_val::Float64)
        span = t_val - a_lo
        span <= 0.0 && return -rem_mass
        acc = 0.0
        @inbounds for i in eachindex(_GL32_NODES)
            x = a_lo + span * _GL32_NODES[i]
            v = density_fn(x)
            if isfinite(v) && v > 0.0
                acc += _GL32_WEIGHTS[i] * v
            end
        end
        return acc * span - rem_mass
    end

    age = if rem_mass <= 0.0
        a_lo
    elseif rem_mass >= tbl.panel_mass[p_idx] || sub_cdf_fin(a_hi) <= 0.0
        a_hi
    else
        Roots.find_zero(sub_cdf_fin, (a_lo, a_hi), Roots.Bisection(); xatol = 0.0, xrtol = 1e-13)
    end
    if isfinite(tbl.t_cap) && age >= tbl.t_cap
        return prevfloat(tbl.t_cap)
    end
    return age
end

function _get_cached_age_table(key, builder::Function)::_AgeDensityTable
    Base.@lock _AGE_TABLE_CACHE_LOCK begin
        tbl = get(_AGE_TABLE_CACHE, key, nothing)
        if tbl === nothing
            if length(_AGE_TABLE_CACHE) > 256
                empty!(_AGE_TABLE_CACHE)
            end
            tbl = builder()
            _AGE_TABLE_CACHE[key] = tbl
        end
        return tbl
    end
end

function _dist_upper_cap(d::UnivariateDistribution)::Float64
    if d isa Dirac
        return Float64(_primal_f64(d.value))
    elseif d isa LogNormal && Float64(_primal_f64(d.σ)) == 0.0
        return exp(Float64(_primal_f64(d.μ)))
    end
    hi = try Float64(_primal_f64(Distributions.maximum(d))) catch; Inf end
    return isfinite(hi) ? hi : Inf
end

function _dist_scale_hint(d::UnivariateDistribution)::Float64
    if d isa Dirac
        return max(1e-12, Float64(_primal_f64(d.value)))
    end
    m = try Float64(_primal_f64(mean(d))) catch; NaN end
    if isfinite(m) && m > 0.0
        return m
    end
    q50 = try Float64(_primal_f64(Distributions.median(d))) catch; NaN end
    if isfinite(q50) && q50 > 0.0
        return q50
    end
    return 1.0
end

function _dist_mean_safe(d::UnivariateDistribution)::Float64
    m = try Float64(_primal_f64(Distributions.mean(d))) catch; NaN end
    !isnan(m) && return m
    t_cap = _dist_upper_cap(d)
    if isfinite(t_cap) && t_cap <= 0.0
        return 0.0
    end
    s = _dist_scale_hint(d)
    ek = Float64[]
    _collect_dist_age_knots!(ek, d, t_cap)
    ccdf_fn = _dist_partype(d) <: AbstractFloat ? (t -> _safe_ccdf(d, t)) :
              (t -> exp(Float64(_primal_f64(_logccdf_ad(d, t, 0.0)))))
    tbl = try
        _build_age_density_table(ccdf_fn, t_cap, s; extra_knots = ek)
    catch
        nothing
    end
    return tbl !== nothing ? tbl.total_mass : m
end

function _dist_var_safe(d::UnivariateDistribution)::Float64
    v = try Float64(_primal_f64(Distributions.var(d))) catch; NaN end
    !isnan(v) && return v
    m = _dist_mean_safe(d)
    isfinite(m) || return Inf
    t_cap = _dist_upper_cap(d)
    if isfinite(t_cap) && t_cap <= 0.0
        return 0.0
    end
    s = _dist_scale_hint(d)
    ek = Float64[]
    _collect_dist_age_knots!(ek, d, t_cap)
    ccdf_fn = _dist_partype(d) <: AbstractFloat ? (t -> _safe_ccdf(d, t)) :
              (t -> exp(Float64(_primal_f64(_logccdf_ad(d, t, 0.0)))))
    tbl2 = try
        _build_age_density_table(t -> 2.0 * t * ccdf_fn(t), t_cap, s; extra_knots = ek)
    catch
        nothing
    end
    tbl2 !== nothing && return max(0.0, tbl2.total_mass - m * m)
    return v
end

"""
Sample age `a` from unnormalized density `w(a) = exp(-r * a) * S(a)` on `[0, t_cap]`
using exact analytic formulas when available or high-precision piecewise Gauss–Legendre
CDF inversion via `Roots.find_zero`.
"""
function _sample_age_from_density(noise::AbstractSellkeNoise, density_fn::Function,
                                  t_cap::Float64, scale_hint::Float64,
                                  entity_id::UInt64, sub_id::Integer;
                                  cache_key = nothing,
                                  extra_knots::Vector{Float64} = Float64[],
                                  uniform_panels::Int = 0)::Float64
    tbl = if cache_key !== nothing
        _get_cached_age_table(cache_key, () -> _build_age_density_table(density_fn, t_cap, scale_hint; extra_knots = extra_knots, uniform_panels = uniform_panels))
    else
        _build_age_density_table(density_fn, t_cap, scale_hint; extra_knots = extra_knots, uniform_panels = uniform_panels)
    end
    return _sample_from_age_table(noise, tbl, entity_id, sub_id)
end

function _sample_euler_lotka_single(noise::AbstractSellkeNoise, d::UnivariateDistribution, r::Float64,
                                    entity_id::UInt64, sub_id::Integer)::Float64
    if d isa Exponential
        sc_d = Float64(Distributions.scale(d))
        (sc_d > 0.0) || throw(ArgumentError("Stationary/growth initial age distribution requires positive dwell scale; got $sc_d for $d."))
        if r == 0.0 && !isfinite(sc_d)
            throw(ArgumentError("`:equilibrium` initial condition requires finite positive mean sojourn E[D]; got Inf for $d."))
        end
        e_draw = draw_exp(noise, LANE_INIT, entity_id, sub_id, 1)
        if !isfinite(sc_d)
            return e_draw / r
        end
        return (r * sc_d > 1.0) ? (e_draw / (r + 1.0 / sc_d)) : ((e_draw * sc_d) / (1.0 + r * sc_d))
    elseif d isa Dirac
        tau = Float64(d.value)
        tau > 0.0 || throw(ArgumentError("Stationary/growth initial age distribution is undefined for zero-duration dwell `Dirac($tau)` (zero normalizing integral)."))
        if !isfinite(tau)
            r > 0.0 || throw(ArgumentError("`:equilibrium` initial condition requires finite positive mean sojourn E[D]; got Inf for $d."))
            return draw_exp(noise, LANE_INIT, entity_id, sub_id, 1) / r
        end
        u = draw_uniform(noise, LANE_INIT, entity_id, sub_id, 1)
        rt = r * tau
        age = if r == 0.0
            u * tau
        elseif rt < 1e-8
            # R25-M30: Avoid r * tau underflow to 0 in small-rate limit
            u * tau * (1.0 - 0.5 * (1.0 - u) * rt)
        else
            -log1p(-u * (-expm1(-rt))) / r
        end
        return age >= tau ? prevfloat(tau) : age
    elseif d isa LogNormal && Float64(d.σ) == 0.0
        return _sample_euler_lotka_single(noise, Dirac(exp(Float64(d.μ))), r, entity_id, sub_id)
    elseif d isa Pareto && r == 0.0
        # R25-H8: Exact closed-form equilibrium-age sampler for finite-mean Pareto(α, θ) (α > 1)
        α_p = Float64(Distributions.shape(d))
        θ_p = Float64(Distributions.scale(d))
        (isfinite(α_p) && α_p > 1.0 && isfinite(θ_p) && θ_p > 0.0) ||
            throw(ArgumentError("`:equilibrium` initial condition requires finite positive mean sojourn E[D]; got Inf for $d."))
        u = draw_uniform(noise, LANE_INIT, entity_id, sub_id, 1)
        p_lo = (α_p - 1.0) / α_p
        if u <= p_lo
            return min(prevfloat(θ_p), (u / p_lo) * θ_p)
        else
            rem_u = max(nextfloat(0.0), 1.0 - u)
            return exp(log(θ_p) - (log(α_p) + log(rem_u)) / (α_p - 1.0))
        end
    elseif d isa Distributions.DiscreteNonParametric
        # Exact piecewise-exponential density f_A(a) ∝ exp(-r*a) * P(D > a) across sorted support atoms
        xs_raw = Distributions.support(d)
        ps_raw = Distributions.probs(d)
        n_a = length(xs_raw)
        ord = sortperm(xs_raw)
        xs = Float64[Float64(xs_raw[i]) for i in ord]
        ps = Float64[Float64(ps_raw[i]) for i in ord]
        if r == 0.0 && any(i -> ps[i] > 0.0 && !isfinite(xs[i]), 1:n_a)
            throw(ArgumentError("`:equilibrium` initial condition requires finite positive mean sojourn E[D]; got Inf for $d."))
        end
        # Reverse cumulative survival suf[i] = ∑_{j >= i} ps[j] avoids catastrophic subtraction of tiny tail mass
        suf = Vector{Float64}(undef, n_a + 1)
        suf[n_a + 1] = 0.0
        @inbounds for i in n_a:-1:1
            suf[i] = suf[i + 1] + ps[i]
        end
        # Build intervals [a_k, b_k) with constant survival S_k = P(D > a_k)
        lo_v = Float64[]
        hi_v = Float64[]
        w_v  = Float64[]
        prev_x = 0.0
        for i in 1:n_a
            xi = xs[i]
            surv = suf[i]
            if xi > prev_x && surv > 0.0
                wk = if !isfinite(xi)
                    # r > 0.0 guaranteed above
                    surv * exp(-r * prev_x) / r
                elseif r == 0.0
                    surv * (xi - prev_x)
                else
                    Δ = xi - prev_x
                    rΔ = r * Δ
                    surv * exp(-r * prev_x) * (rΔ < 1e-8 ? (Δ * (1.0 - 0.5 * rΔ)) : (-expm1(-rΔ) / r))
                end
                if wk > 0.0 && isfinite(wk)
                    push!(lo_v, prev_x)
                    push!(hi_v, xi)
                    push!(w_v, wk)
                end
            end
            if xi >= 0.0
                prev_x = max(prev_x, xi)
                !isfinite(prev_x) && break
            end
        end
        tot_w = sum(w_v)
        (isfinite(tot_w) && tot_w > 0.0) ||
            throw(ArgumentError("Initial age density has zero or non-finite normalizing integral ($tot_w) for $d."))
        u = draw_uniform(noise, LANE_INIT, entity_id, sub_id, 1)
        target = u * tot_w
        acc = 0.0
        idx = length(w_v)
        for k in eachindex(w_v)
            acc += w_v[k]
            if acc >= target
                idx = k
                break
            end
        end
        prev_acc = acc - w_v[idx]
        v_loc = clamp((target - prev_acc) / w_v[idx], 0.0, 1.0)
        a_lo = lo_v[idx]
        a_hi = hi_v[idx]
        if !isfinite(a_hi)
            return a_lo - log1p(-min(v_loc, prevfloat(1.0))) / r
        end
        age = if r == 0.0
            a_lo + v_loc * (a_hi - a_lo)
        else
            Δ = a_hi - a_lo
            rΔ = r * Δ
            rΔ < 1e-8 ? (a_lo + v_loc * Δ * (1.0 - 0.5 * rΔ * (1.0 - v_loc))) :
                        (a_lo - log1p(v_loc * expm1(-rΔ)) / r)
        end
        return age >= a_hi ? prevfloat(a_hi) : max(a_lo, age)
    else
        if r == 0.0
            m = _dist_mean_safe(d)
            (isfinite(m) && m > 0.0) ||
                throw(ArgumentError("`:equilibrium` initial condition requires finite positive mean sojourn E[D]; got $m for $d."))
        end
        t_cap = _dist_upper_cap(d)
        s_hint = r > 0.0 ? min(_dist_scale_hint(d), 1.0 / r) : _dist_scale_hint(d)
        ek = Float64[]
        _collect_dist_age_knots!(ek, d, t_cap)
        r > 0.0 && push!(ek, 1.0 / r)
        return _sample_age_from_density(noise, a -> exp(-r * a) * _safe_ccdf(d, a),
                                        t_cap, s_hint, entity_id, sub_id;
                                        cache_key = (:el_single, d, r),
                                        extra_knots = ek)
    end
end

function _integrate_exp_surv(d::UnivariateDistribution, r::Float64)::Float64
    if r == 0.0
        m = _dist_mean_safe(d)
        (isfinite(m) && m >= 0.0) ||
            throw(ArgumentError("`:equilibrium` initial condition requires finite non-negative mean sojourn E[D]; got $m for $d."))
        return m
    end
    if d isa Exponential
        sc_d = Float64(scale(d))
        return isinf(sc_d) ? (1.0 / r) : ((r * sc_d > 1.0) ? (1.0 / (r + 1.0 / sc_d)) : (sc_d / (1.0 + r * sc_d)))
    elseif d isa Dirac
        tau_d = Float64(d.value)
        rt_d = r * tau_d
        return rt_d < 1e-8 ? (tau_d * (1.0 - 0.5 * rt_d)) : (-expm1(-rt_d) / r)
    elseif d isa LogNormal && Float64(d.σ) == 0.0
        tau_d = exp(Float64(d.μ))
        isinf(tau_d) && return 1.0 / r
        rt_d = r * tau_d
        return rt_d < 1e-8 ? (tau_d * (1.0 - 0.5 * rt_d)) : (-expm1(-rt_d) / r)
    elseif d isa DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        acc = 0.0
        @inbounds for i in eachindex(xs)
            pi = Float64(ps[i])
            pi > 0.0 || continue
            xi = Float64(xs[i])
            xi > 0.0 || continue
            rxi = r * xi
            acc += pi * (isinf(xi) ? (1.0 / r) : (rxi < 1e-8 ? (xi * (1.0 - 0.5 * rxi)) : (-expm1(-rxi) / r)))
        end
        return acc
    end
    t_cap = _dist_upper_cap(d)
    if isfinite(t_cap) && t_cap <= 0.0
        return 0.0
    end
    _safe_ccdf(d, 0.0) <= 0.0 && return 0.0
    s_hint = min(_dist_scale_hint(d), 1.0 / r)
    ek = Float64[1.0 / r]
    _collect_dist_age_knots!(ek, d, t_cap)
    tbl = _build_age_density_table(t -> exp(-r * t) * _safe_ccdf(d, t), t_cap, s_hint; extra_knots = ek)
    return tbl.total_mass
end

function _sample_given_age(noise::AbstractSellkeNoise, spec::CompiledAutonomousExit, age::Float64,
                           entity_id::UInt64, t0::Float64 = 0.0)
    pol = spec.policy
    if pol === :absorbing
        return (Inf, nothing, 0)
    elseif pol === :markov
        # Memoryless exponential exits
        return sample_autonomous_hop(noise, spec, entity_id, 1)
    elseif pol === :competing
        # ADR-006: independent latent times -> independent conditional residuals τ_k - a | τ_k > a!
        # Entry-time-dependent `~ Dist(t)` evaluates at true cohort entry time `t_birth = t0 - age`.
        t_birth = t0 - age
        best_τ = Inf
        best_k = 1
        @inbounds for k in eachindex(spec.dists)
            dk = (spec.has_time_dep && spec.dist_time_dep[k]) ?
                 _eval_dist_at(spec.dist_fns[k], spec.p_sym, t_birth, true) :
                 spec.dists[k]
            τk = sample_conditional_residual(noise, dk, age, LANE_DWELL, entity_id, k, 1)
            if τk < best_τ
                best_τ = τk
                best_k = k
            end
        end
        return (best_τ, spec.dest_idxs[best_k], spec.rx_idxs[best_k])
    elseif pol === :branching
        # ADR-006: posterior branch weights ∝ p_k * S_k(a) in log-space (underflow-safe at extreme ages)
        n_b = length(spec.branch_dists)
        lws = Vector{Float64}(undef, n_b)
        max_lw = -Inf
        @inbounds for k in 1:n_b
            pk = spec.branch_probs[k]
            lc = pk > 0.0 ? _safe_logccdf(spec.branch_dists[k], age) : -Inf
            lw = (pk > 0.0 && isfinite(lc)) ? (log(pk) + lc) : -Inf
            lws[k] = lw
            lw > max_lw && (max_lw = lw)
        end
        isfinite(max_lw) || throw(DomainError(age, "Impossible initial age $age for BranchingSojourn: all branch survivals are 0."))
        w = Float64[isfinite(lws[k]) ? exp(lws[k] - max_lw) : 0.0 for k in 1:n_b]
        k = draw_categorical(noise, w, entity_id, 0, 1)
        τ = sample_conditional_residual(noise, spec.branch_dists[k], age, LANE_DWELL, entity_id, 0, 1)
        return (τ, spec.branch_dest_idxs[k], spec.branch_rx_idxs[k])
    elseif pol === :composite
        # ADR-006: reweight internal branches by p_k * S_k(a) in log-space, draw internal conditional residual
        # and independent external conditional residuals τ_ext - a | τ_ext > a
        n_b = length(spec.branch_dists)
        lws = Vector{Float64}(undef, n_b)
        max_lw = -Inf
        @inbounds for k in 1:n_b
            pk = spec.branch_probs[k]
            lc = pk > 0.0 ? _safe_logccdf(spec.branch_dists[k], age) : -Inf
            lw = (pk > 0.0 && isfinite(lc)) ? (log(pk) + lc) : -Inf
            lws[k] = lw
            lw > max_lw && (max_lw = lw)
        end
        isfinite(max_lw) || throw(DomainError(age, "Impossible initial age $age for composite branch: internal survival is 0."))
        w = Float64[isfinite(lws[k]) ? exp(lws[k] - max_lw) : 0.0 for k in 1:n_b]
        k_int = draw_categorical(noise, w, entity_id, 0, 1)
        τ_int = sample_conditional_residual(noise, spec.branch_dists[k_int], age, LANE_DWELL, entity_id, 0, 1)
        best_τ = τ_int
        best_dest = spec.branch_dest_idxs[k_int]
        best_rx = spec.branch_rx_idxs[k_int]
        t_birth = t0 - age
        @inbounds for e in eachindex(spec.ext_dists)
            de = (spec.has_time_dep && spec.ext_time_dep[e]) ?
                 _eval_dist_at(spec.ext_dist_fns[e], spec.p_sym, t_birth, true) :
                 spec.ext_dists[e]
            τe = sample_conditional_residual(noise, de, age, LANE_DWELL, entity_id, 1000 + e, 1)
            if τe < best_τ
                best_τ = τe
                best_dest = spec.ext_dest_idxs[e]
                best_rx = spec.ext_rx_idxs[e]
            end
        end
        return (best_τ, best_dest, best_rx)
    else
        error("Unknown autonomous exit policy `:$pol`.")
    end
end

function _sample_initial_autonomous_hop_with_age(noise::AbstractSellkeNoise, spec::CompiledAutonomousExit,
                                                 ic, comp_name::Symbol, occ_idx::Int,
                                                 entity_id::UInt64, t0::Float64 = 0.0)
    if ic === :fresh
        τ, dest_i, rx = _sample_autonomous_hop_at(noise, spec, entity_id, 1, t0)
        return (τ, dest_i == 0 ? nothing : dest_i, rx, 0.0)
    elseif ic isa InitialHistory
        ages_vec = get(ic.ages, comp_name, nothing)
        if ages_vec === nothing
            τ, dest_i, rx = _sample_autonomous_hop_at(noise, spec, entity_id, 1, t0)
            return (τ, dest_i == 0 ? nothing : dest_i, rx, 0.0)
        end
        occ_idx <= length(ages_vec) ||
            throw(ArgumentError("InitialHistory for `$comp_name` provided $(length(ages_vec)) ages, but compartment has at least $occ_idx initial occupants."))
        age = ages_vec[occ_idx]
        τ, dest, rx = _sample_given_age(noise, spec, age, entity_id, t0)
        return (τ, dest, rx, age)
    elseif ic === :equilibrium || ic isa GrowthAge
        if spec.has_time_dep
            throw(ArgumentError("Stationary/growth initial age distribution (`$ic`) is undefined for compartment `$comp_name` with entry-time-dependent dwell `~ Dist(t)`. Use `initial_condition = :fresh`, `InitialHistory(...)`, or `AgeDensity(...)`."))
        end
        r = ic === :equilibrium ? 0.0 : ic.r
        pol = spec.policy
        if pol === :absorbing
            a = r > 0.0 ? (draw_exp(noise, LANE_INIT, entity_id, 0, 1) / r) : 0.0
            return (Inf, nothing, 0, a)
        elseif pol === :markov
            # Memoryless exit; exact Euler–Lotka age density is Exponential(1 / (r + total_rate))
            λ_age = r + spec.total_rate
            a = λ_age > 0.0 ? (draw_exp(noise, LANE_INIT, entity_id, 0, 1) / λ_age) : 0.0
            τ, dest, rx = sample_autonomous_hop(noise, spec, entity_id, 1)
            return (τ, dest, rx, a)
        elseif pol === :competing
            dists_t0 = spec.has_time_dep ?
                       UnivariateDistribution[spec.dist_time_dep[k] ? _eval_dist_at(spec.dist_fns[k], spec.p_sym, t0, true) : spec.dists[k] for k in eachindex(spec.dists)] :
                       spec.dists
            if length(dists_t0) == 1
                a = _sample_euler_lotka_single(noise, dists_t0[1], r, entity_id, 0)
            else
                t_cap = minimum(_dist_upper_cap(d) for d in dists_t0)
                s_hint = minimum(_dist_scale_hint(d) for d in dists_t0)
                if r > 0.0
                    s_hint = min(s_hint, 1.0 / r)
                end
                ek_comp = Float64[]
                for d in dists_t0
                    _collect_dist_age_knots!(ek_comp, d, t_cap)
                end
                r > 0.0 && push!(ek_comp, 1.0 / r)
                surv_prod = a -> begin
                    p = exp(-r * a)
                    for d in dists_t0
                        p *= _safe_ccdf(d, a)
                    end
                    p
                end
                a = _sample_age_from_density(noise, surv_prod, t_cap, s_hint, entity_id, 0;
                                             cache_key = (:el_comp, Tuple(dists_t0), r),
                                             extra_knots = ek_comp)
            end
            τ, dest, rx = _sample_given_age(noise, spec, a, entity_id, t0)
            return (τ, dest, rx, a)
        elseif pol === :branching
            w = [spec.branch_probs[k] * _integrate_exp_surv(spec.branch_dists[k], r)
                 for k in eachindex(spec.branch_dists)]
            sum(w) > 0.0 ||
                throw(ArgumentError("`:equilibrium` / `GrowthAge` initial condition requires strictly positive mixture mean sojourn for compartment `$comp_name`."))
            k = draw_categorical(noise, w, entity_id, 0, 1)
            a = _sample_euler_lotka_single(noise, spec.branch_dists[k], r, entity_id, k)
            τ = sample_conditional_residual(noise, spec.branch_dists[k], a, LANE_DWELL, entity_id, 0, 1)
            return (τ, spec.branch_dest_idxs[k], spec.branch_rx_idxs[k], a)
        elseif pol === :composite
            ext_t0 = spec.has_time_dep ?
                     UnivariateDistribution[spec.ext_time_dep[e] ? _eval_dist_at(spec.ext_dist_fns[e], spec.p_sym, t0, true) : spec.ext_dists[e] for e in eachindex(spec.ext_dists)] :
                     spec.ext_dists
            cap_ext = minimum(_dist_upper_cap(d) for d in ext_t0)
            cap_int = maximum(_dist_upper_cap(d) for d in spec.branch_dists)
            t_cap = min(cap_ext, cap_int)
            s_hint = min(minimum(_dist_scale_hint(d) for d in ext_t0),
                         minimum(_dist_scale_hint(d) for d in spec.branch_dists))
            if r > 0.0
                s_hint = min(s_hint, 1.0 / r)
            end
            ek_composite = Float64[]
            for d in ext_t0
                _collect_dist_age_knots!(ek_composite, d, t_cap)
            end
            for d in spec.branch_dists
                _collect_dist_age_knots!(ek_composite, d, t_cap)
            end
            r > 0.0 && push!(ek_composite, 1.0 / r)
            surv_comp = a -> begin
                s_ext = 1.0
                for d in ext_t0
                    s_ext *= _safe_ccdf(d, a)
                end
                s_ext == 0.0 && return 0.0
                s_int = 0.0
                for k in eachindex(spec.branch_dists)
                    s_int += spec.branch_probs[k] * _safe_ccdf(spec.branch_dists[k], a)
                end
                exp(-r * a) * s_ext * s_int
            end
            a = _sample_age_from_density(noise, surv_comp, t_cap, s_hint, entity_id, 0;
                                         cache_key = (:el_composite, Tuple(ext_t0), Tuple(spec.branch_dists), Tuple(spec.branch_probs), r),
                                         extra_knots = ek_composite)
            τ, dest, rx = _sample_given_age(noise, spec, a, entity_id, t0)
            return (τ, dest, rx, a)
        else
            τ, dest, rx = sample_autonomous_hop(noise, spec, entity_id, 1)
            return (τ, dest, rx, 0.0)
        end
    elseif ic isa AgeDensity
        a = if ic.source isa UnivariateDistribution
            d_age = isfinite(ic.max_age) ? Distributions.truncated(ic.source, 0.0, ic.max_age) : ic.source
            draw_from_dist(noise, LANE_INIT, d_age, entity_id, 0, 1)
        else
            s_hint = if !isempty(spec.dists)
                minimum(_dist_scale_hint(d) for d in spec.dists)
            elseif !isempty(spec.branch_dists)
                minimum(_dist_scale_hint(d) for d in spec.branch_dists)
            else
                1.0
            end
            # Build table per solve for user callables so mutable closure state (e.g. Ref) is never stale
            u_panels = isfinite(ic.max_age) ? 32 : 0
            _sample_age_from_density(noise, x -> Float64(ic.source(x)), ic.max_age, s_hint, entity_id, 0;
                                     cache_key = nothing,
                                     uniform_panels = u_panels)
        end
        τ, dest, rx = _sample_given_age(noise, spec, a, entity_id, t0)
        return (τ, dest, rx, a)
    else
        throw(ArgumentError("Unsupported initial condition `$ic`."))
    end
end

"""
    sample_initial_autonomous_hop(noise, spec, ic, comp_name, occ_idx, entity_id) -> (τ, dest, rx_idx)

Sample the first hop (at `t = t0`) for initial occupant `#occ_idx` in autonomous
compartment `comp_name` under policy `ic` (`:fresh`, `:equilibrium`, `GrowthAge(r)`,
`AgeDensity(f)`, or `InitialHistory(ages)`) per ADR-006.
Shared verbatim between `SellkeFinalSize` and `SellkeIndividual`.
"""
function sample_initial_autonomous_hop(noise::AbstractSellkeNoise, spec::CompiledAutonomousExit,
                                       ic, comp_name::Symbol, occ_idx::Int,
                                       entity_id::UInt64, t0::Float64 = 0.0)
    τ, dest, rx, _ = _sample_initial_autonomous_hop_with_age(noise, spec, ic, comp_name, occ_idx, entity_id, t0)
    return (τ, dest, rx)
end

# ---------------------------------------------------------------------------
# Extracting reaction tag & building compiled autonomous exit table
# ---------------------------------------------------------------------------

function _extract_rx_sellke_tag(misc)::Union{Nothing, Symbol}
    if misc isa NamedTuple && haskey(misc, :sellke_rx)
        return Symbol(misc.sellke_rx)
    end
    return nothing
end

function _extract_rx_sellke_role(misc)::Union{Nothing, Symbol}
    if misc isa NamedTuple && haskey(misc, :sellke_role)
        return Symbol(misc.sellke_role)
    end
    return nothing
end

function _param_symbol_dict(adapted::AdaptedSystem, param_values::Dict{Any, Float64})::Dict{Symbol, Float64}
    out = Dict{Symbol, Float64}()
    for (p, pname) in zip(adapted.parameters, adapted.parameter_names)
        if haskey(param_values, p)
            out[pname] = param_values[p]
        end
    end
    return out
end

function _extract_misc_dwell_spec(misc)
    if misc isa NamedTuple && haskey(misc, :dwell)
        dtag = Symbol(misc.dwell)
        if dtag === :exponential
            return (dwell = :exponential,)
        elseif dtag === :fixed
            return (dwell = :fixed,)
        elseif dtag === :gamma
            haskey(misc, :shape) || throw(ArgumentError("[misc = (dwell = :gamma, ...)] requires `shape`."))
            sh = Float64(misc.shape)
            sh > 0.0 || throw(ArgumentError("[misc = (dwell = :gamma, shape = $sh)] requires shape > 0."))
            return (dwell = :gamma, shape = sh)
        elseif dtag === :weibull
            haskey(misc, :shape) || throw(ArgumentError("[misc = (dwell = :weibull, ...)] requires `shape`."))
            sh = Float64(misc.shape)
            sh > 0.0 || throw(ArgumentError("[misc = (dwell = :weibull, shape = $sh)] requires shape > 0."))
            return (dwell = :weibull, shape = sh)
        elseif dtag === :lognormal
            haskey(misc, :cv) || throw(ArgumentError("[misc = (dwell = :lognormal, ...)] requires `cv`."))
            cv = Float64(misc.cv)
            cv > 0.0 || throw(ArgumentError("[misc = (dwell = :lognormal, cv = $cv)] requires cv > 0."))
            return (dwell = :lognormal, cv = cv)
        else
            throw(ArgumentError("Unsupported `[misc = (dwell = :$dtag, ...)]`; expected `:exponential`, `:gamma`, `:weibull`, `:lognormal`, or `:fixed`."))
        end
    end
    return nothing
end

function _build_misc_dwell_dist(mspec::NamedTuple, total_rate::Float64)::UnivariateDistribution
    mean_d = 1.0 / total_rate
    dtag = mspec.dwell
    if dtag === :exponential
        return Exponential(mean_d)
    elseif dtag === :fixed
        return Dirac(mean_d)
    elseif dtag === :gamma
        k = mspec.shape
        return Gamma(k, mean_d / k)
    elseif dtag === :weibull
        k = mspec.shape
        scale_w = mean_d / SpecialFunctions.gamma(1.0 + 1.0 / k)
        return Weibull(k, scale_w)
    elseif dtag === :lognormal
        return lognormal_mean_cv(mean_d, mspec.cv)
    else
        error("Unsupported misc dwell tag `:$dtag`.")
    end
end

function _has_nonexponential_metadata(adapted::AdaptedSystem)::Bool
    meta = adapted.system_metadata
    if meta !== nothing
        for (_, v) in meta.reaction_specs
            if v isa PassageSpec || v isa BranchSpec || v isa ThresholdSpec
                return true
            end
        end
    end
    for rx in adapted.reactions
        if rx.misc isa NamedTuple && haskey(rx.misc, :dwell) && rx.misc.dwell !== :exponential
            return true
        end
    end
    return false
end

function _has_time_dep_passages(adapted::AdaptedSystem)::Bool
    meta = adapted.system_metadata
    meta === nothing && return false
    for (_, v) in meta.reaction_specs
        if v isa PassageSpec && v.time_dependent
            return true
        end
    end
    return false
end

"""
    _compile_driven_thresholds(report::CompilationReport) -> Dict{Int, UnivariateDistribution}

Return a mapping `rx_idx => UnivariateDistribution` for every active driven reaction
carrying a `[threshold = Dist]` (`ThresholdSpec`) annotation.
"""
function _compile_driven_thresholds(report::CompilationReport)::Dict{Int, UnivariateDistribution}
    sc = report.structural
    adapted = sc.adapted
    meta = adapted.system_metadata
    out = Dict{Int, UnivariateDistribution}()
    meta === nothing && return out
    thresh_by_tag = Dict{Symbol, ThresholdSpec}()
    for (_, v) in meta.reaction_specs
        if v isa ThresholdSpec
            thresh_by_tag[v.rx_tag] = v
        end
    end
    isempty(thresh_by_tag) && return out
    p_sym = _param_symbol_dict(adapted, report.param_values)
    for r_idx in report.active_reactions
        tag = _extract_rx_sellke_tag(adapted.reactions[r_idx].misc)
        if tag !== nothing && haskey(thresh_by_tag, tag)
            tspec = thresh_by_tag[tag]
            d = _eval_dist(tspec.dist_fn, p_sym)
            out[r_idx] = d
        end
    end
    return out
end

"""
    compile_autonomous_exits(report::CompilationReport) -> Dict{Int, CompiledAutonomousExit}

Compile per-compartment `CompiledAutonomousExit` specs for every autonomous compartment
`u ∈ U`, reconciling Catalyst rates with `SellkeSystemMetadata` (`PassageSpec` / `BranchSpec`)
and enforcing strict conflict rejection (ADR-001, ADR-003).
"""
function compile_autonomous_exits(report::CompilationReport)::Dict{Int, CompiledAutonomousExit}
    Base.@lock _SYMBOLICS_LOCK begin
        return _compile_autonomous_exits_impl(report)
    end
end

function _compile_autonomous_exits_impl(report::CompilationReport)::Dict{Int, CompiledAutonomousExit}
    sc = report.structural
    adapted = sc.adapted
    meta = adapted.system_metadata
    p_sym = _param_symbol_dict(adapted, report.param_values)
    sps_names = adapted.species_names
    active_set = Set(report.active_reactions)

    # Precollect all `:sellke_rx` tags actually present on `adapted.reactions` so tag-bound
    # `@sellke_network` specs never fall back to `(source, dest)` matching on unrelated untagged reactions.
    all_rx_tags = Set{Symbol}()
    for rx in adapted.reactions
        t = _extract_rx_sellke_tag(rx.misc)
        t !== nothing && push!(all_rx_tags, t)
    end

    # Index PassageSpecs by rx_tag and untagged (with_sellke) specs by (source, dest)
    passage_by_tag = Dict{Symbol, PassageSpec}()
    passage_by_rx_pair = Dict{Tuple{Symbol, Union{Symbol, Nothing}}, PassageSpec}()
    branch_by_source = Dict{Symbol, BranchSpec}()

    if meta !== nothing
        for (k, v) in meta.reaction_specs
            if v isa PassageSpec
                passage_by_tag[v.rx_tag] = v
                if v.source !== :_ && !(v.rx_tag in all_rx_tags)
                    pair_key = (v.source, v.dest)
                    if haskey(passage_by_rx_pair, pair_key)
                        dst_str = v.dest === nothing ? "∅" : string(v.dest)
                        throw(ArgumentError("Duplicate unresolved exit specification for `$(v.source) --> $dst_str`."))
                    end
                    passage_by_rx_pair[pair_key] = v
                end
            elseif v isa BranchSpec
                if haskey(branch_by_source, v.source)
                    throw(ArgumentError("Conflicting multiple `@branch` specifications for compartment `$(v.source)`."))
                end
                branch_by_source[v.source] = v
            end
        end
    end

    # Reject non-exponential dwell specs placed on DRIVEN compartments (ADR-001)
    driven_set = Set(sc.driven)
    for r_idx in report.active_reactions
        src = sc.reaction_sources[r_idx]
        src === nothing && continue
        src in driven_set || continue
        rx = adapted.reactions[r_idx]
        tag = _extract_rx_sellke_tag(rx.misc)
        src_sym = sps_names[src]
        dest_idx = sc.reaction_dests[r_idx]
        dest_sym = dest_idx === nothing ? nothing : sps_names[dest_idx]
        misc_spec = _extract_misc_dwell_spec(rx.misc)
        if (tag !== nothing && haskey(passage_by_tag, tag)) ||
           haskey(branch_by_source, src_sym) ||
           haskey(passage_by_rx_pair, (src_sym, dest_sym)) ||
           (misc_spec !== nothing && misc_spec.dwell !== :exponential)
            throw(ArgumentError("Non-exponential passage-time specification (`~ Dist`, `@branch`, or `[misc = (dwell = ...)]`) is only valid on autonomous compartments, not driven compartment `$src_sym`."))
        end
    end

    # Build symbolic parameter substitution for Markovian autonomous per-capita rates
    subs_map = Dict{Any, Any}(p => v for (p, v) in report.param_values)

    # Compile exits for Pass-2 active autonomous compartments (union of sc.autonomous and any
    # Pass-1 driven compartments whose driven exits were zero-pruned in Pass 2)
    auto_comp_list = copy(sc.autonomous)
    if report.level1 !== nothing
        for u_i in report.level1.autonomous
            (u_i in auto_comp_list) || push!(auto_comp_list, u_i)
        end
    else
        counter_set = Set(sc.counter_indices)
        thresh_tags = Set{Symbol}()
        flow_tags = Set{Symbol}()
        if adapted.system_metadata !== nothing
            for (_, v) in adapted.system_metadata.reaction_specs
                if v isa ThresholdSpec
                    push!(thresh_tags, v.rx_tag)
                end
            end
            if adapted.system_metadata.flow_spec !== nothing
                for k in keys(adapted.system_metadata.flow_spec.rx_multipliers)
                    push!(flow_tags, k)
                end
            end
        end
        for u_i in eachindex(adapted.species)
            (u_i in counter_set || u_i in auto_comp_list) && continue
            src_sym_i = adapted.species_names[u_i]
            has_br_i = haskey(branch_by_source, src_sym_i)
            is_dr_now = any(report.active_reactions) do r_idx
                sc.reaction_sources[r_idx] == u_i || return false
                rx_misc = adapted.reactions[r_idx].misc
                rtag = (rx_misc isa NamedTuple && haskey(rx_misc, :sellke_rx)) ? rx_misc.sellke_rx : nothing
                if (!isempty(thresh_tags) || !isempty(flow_tags)) && rtag !== nothing &&
                   ((rtag in thresh_tags) || (rtag in flow_tags))
                    return true
                end
                sub_h = Symbolics.substitute(sc.per_capita_hazards[r_idx], subs_map)
                # Intervention-protected reactions (whether zero or partially zeroed like `δ + θ*Q/N`)
                # remain in `report.kept_param_rxs`; check original symbolic hazard for species dependence.
                h_eff = (r_idx in report.kept_param_rxs || _is_symbolically_zero(sub_h)) ? sc.per_capita_hazards[r_idx] : sub_h
                dst_idx = sc.reaction_dests[r_idx]
                dst_sym = dst_idx === nothing ? nothing : adapted.species_names[dst_idx]
                has_explicit_dwell = (rx_misc isa NamedTuple && haskey(rx_misc, :dwell) && rx_misc.dwell !== :exponential) ||
                                     (rtag !== nothing && haskey(passage_by_tag, rtag)) ||
                                     (rtag === nothing && haskey(passage_by_rx_pair, (src_sym_i, dst_sym))) ||
                                     (has_br_i && rtag !== nothing && rtag in branch_by_source[src_sym_i].rx_tags)
                is_td_markov = adapted.reactions[r_idx].time_dependent && !has_explicit_dwell
                return !sc.linear_in_source[r_idx] || _depends_on_any_species(h_eff, adapted.species) || is_td_markov
            end
            is_dr_now || push!(auto_comp_list, u_i)
        end
    end

    bound_rx_tags = Set{Symbol}()
    for k_t in keys(passage_by_tag)
        k_t in all_rx_tags && push!(bound_rx_tags, k_t)
    end
    for b_v in values(branch_by_source)
        for b_t in b_v.rx_tags
            b_t in all_rx_tags && push!(bound_rx_tags, b_t)
        end
    end

    result = Dict{Int, CompiledAutonomousExit}()
    for u_idx in auto_comp_list
        u_sym = sps_names[u_idx]
        # Gather active outgoing reactions from u_idx
        out_rxs = Int[]
        for r_idx in report.active_reactions
            if sc.reaction_sources[r_idx] == u_idx
                push!(out_rxs, r_idx)
            end
        end

        if isempty(out_rxs)
            # Record any structurally outgoing @branch reactions pruned in Pass 2 as suppressed
            # so converters never re-emit their raw Catalyst surrogate rates!
            suppr_empty = Int[]
            bspec_empty = get(branch_by_source, u_sym, nothing)
            if bspec_empty !== nothing
                for r_idx in eachindex(adapted.reactions)
                    sc.reaction_sources[r_idx] == u_idx || continue
                    push!(suppr_empty, r_idx)
                end
            end
            result[u_idx] = CompiledAutonomousExit(
                u_idx, :absorbing, Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[], 0.0,
                Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[],
                Int[], Union{Int,Nothing}[], UnivariateDistribution[],
                false, Any[], Bool[], Any[], Bool[], Dict{Symbol, Float64}(), suppr_empty
            )
            continue
        end

        bspec = get(branch_by_source, u_sym, nothing)

        # Check optional zero-macro `[misc = (dwell = ...)]` annotations on exits of u_idx (ADR-001/ADR-003)
        misc_specs = [_extract_misc_dwell_spec(adapted.reactions[r_idx].misc) for r_idx in out_rxs]
        has_any_misc = any(!isnothing, misc_specs)

        if bspec !== nothing
            if has_any_misc
                throw(ArgumentError("Conflicting multi-tier Sellke specification on compartment `$u_sym`: cannot combine `@branch` with `[misc = (dwell = ...)]` (ADR-001)."))
            end
            # Match branch reactions by tag (or fallback by destination), scanning all
            # structural outgoing reactions so Pass-2-pruned zero-weight branches are
            # still recorded in `zero_b_rx_idxs` and suppressed during lowering/NGM.
            all_out_rxs = Int[r_idx for r_idx in eachindex(adapted.reactions) if sc.reaction_sources[r_idx] == u_idx]
            active_out_set = Set{Int}(out_rxs)
            b_rx_idxs = Int[]
            b_dest_idxs = Union{Int, Nothing}[]
            b_weights = Float64[]
            b_dists = UnivariateDistribution[]
            zero_b_rx_idxs = Int[]
            matched_rxs = Set{Int}()

            for (bi, btag) in enumerate(bspec.rx_tags)
                r_match = nothing
                for r_idx in all_out_rxs
                    r_idx in matched_rxs && continue
                    if _extract_rx_sellke_tag(adapted.reactions[r_idx].misc) === btag
                        r_match = r_idx
                        break
                    end
                end
                if r_match === nothing && !(btag in all_rx_tags)
                    # Fallback match by destination symbol ONLY for unresolved untagged `with_sellke` specs
                    # (allowing reactions carrying non-spec tags such as `[sellke_role = ...]`, while never
                    # stealing reactions bound to another tag-bound spec).
                    bdest = bspec.dests[bi]
                    for r_idx in all_out_rxs
                        r_idx in matched_rxs && continue
                        rtag_c = _extract_rx_sellke_tag(adapted.reactions[r_idx].misc)
                        (rtag_c !== nothing && rtag_c in bound_rx_tags) && continue
                        d_idx = sc.reaction_dests[r_idx]
                        d_sym = d_idx === nothing ? nothing : sps_names[d_idx]
                        if d_sym === bdest
                            r_match = r_idx
                            break
                        end
                    end
                end
                if r_match === nothing
                    bdest_str = bspec.dests[bi] === nothing ? "∅" : string(bspec.dests[bi])
                    throw(ArgumentError("`@branch` arm `$u_sym --> $bdest_str` (tag `:$btag`) matched no remaining outgoing reaction from `$u_sym` (ensure every branch arm corresponds 1-to-1 with a distinct reaction and does not target a counter species)."))
                end
                # Reject conflicting PassageSpec attached directly to a @branch reaction (ADR-001)
                rtag_m = _extract_rx_sellke_tag(adapted.reactions[r_match].misc)
                d_idx_m = sc.reaction_dests[r_match]
                d_sym_m = d_idx_m === nothing ? nothing : sps_names[d_idx_m]
                if (rtag_m !== nothing && haskey(passage_by_tag, rtag_m)) ||
                   haskey(passage_by_rx_pair, (u_sym, d_sym_m))
                    throw(ArgumentError("Conflicting multi-tier Sellke specification on compartment `$u_sym`: reaction `$(adapted.reactions[r_match].id)` has both `@branch` and `PassageSpec` (ADR-001)."))
                end
                push!(matched_rxs, r_match)
                w = _eval_scalar(bspec.weight_fns[bi], p_sym)
                if w > 0.0 && (r_match in active_out_set)
                    d = _eval_dist(bspec.dist_fns[bi], p_sym)
                    push!(b_rx_idxs, r_match)
                    push!(b_dest_idxs, sc.reaction_dests[r_match])
                    push!(b_weights, w)
                    push!(b_dists, d)
                else
                    push!(zero_b_rx_idxs, r_match)
                end
            end

            # Check for remaining external competing exits from u_idx (ADR-003 composite)
            raw_ext_rxs = [r_idx for r_idx in out_rxs if !(r_idx in matched_rxs)]
            ext_rxs = Int[]
            ext_dests = Union{Int, Nothing}[]
            ext_dists = UnivariateDistribution[]
            ext_fns = Any[]
            ext_td = Bool[]
            any_ext_td = false
            for r_idx in raw_ext_rxs
                d_idx = sc.reaction_dests[r_idx]
                d_sym = d_idx === nothing ? nothing : sps_names[d_idx]
                tag = _extract_rx_sellke_tag(adapted.reactions[r_idx].misc)
                pspec = tag !== nothing ? get(passage_by_tag, tag, nothing) : nothing
                if pspec === nothing
                    pspec = get(passage_by_rx_pair, (u_sym, d_sym), nothing)
                end
                if pspec !== nothing
                    d_ext = if pspec.time_dependent
                        try _eval_dist_at(pspec.dist_fn, p_sym, 0.0, true) catch; Exponential(1.0) end
                    else
                        _eval_dist_at(pspec.dist_fn, p_sym, 0.0, false)
                    end
                    if pspec.time_dependent || _dist_has_finite_mass_strict(d_ext)
                        push!(ext_rxs, r_idx)
                        push!(ext_dests, d_idx)
                        push!(ext_dists, d_ext)
                        push!(ext_fns, pspec.dist_fn)
                        push!(ext_td, pspec.time_dependent)
                        any_ext_td |= pspec.time_dependent
                    else
                        push!(zero_b_rx_idxs, r_idx)
                    end
                else
                    h_val = _extract_const_float(Symbolics.substitute(sc.per_capita_hazards[r_idx], subs_map))
                    (h_val !== nothing && h_val >= 0.0) ||
                        throw(ArgumentError("Cannot evaluate external competing exit rate for reaction $(adapted.reactions[r_idx].id)."))
                    if h_val > 0.0
                        d_e = Exponential(1.0 / h_val)
                        push!(ext_rxs, r_idx)
                        push!(ext_dests, d_idx)
                        push!(ext_dists, d_e)
                        push!(ext_fns, d_e)
                        push!(ext_td, false)
                    end
                end
            end

            if isempty(b_rx_idxs)
                # All branch weights are zero (e.g. switched off by intervention): degrade cleanly
                if isempty(ext_rxs)
                    result[u_idx] = CompiledAutonomousExit(
                        u_idx, :absorbing, Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[], 0.0,
                        Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[],
                        Int[], Union{Int,Nothing}[], UnivariateDistribution[],
                        false, Any[], Bool[], Any[], Bool[], Dict{Symbol, Float64}(), zero_b_rx_idxs
                    )
                else
                    ext_rates = Float64[d isa Exponential ? inv(Float64(Distributions.scale(d))) : 0.0 for d in ext_dists]
                    all_exp_ext = all(d -> d isa Exponential, ext_dists) && !any_ext_td
                    result[u_idx] = CompiledAutonomousExit(
                        u_idx, all_exp_ext ? :markov : :competing,
                        ext_rxs, ext_dests, ext_rates, ext_dists, sum(ext_rates),
                        Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[],
                        Int[], Union{Int,Nothing}[], UnivariateDistribution[],
                        any_ext_td, ext_fns, ext_td, Any[], Bool[], any_ext_td ? copy(p_sym) : Dict{Symbol, Float64}(),
                        zero_b_rx_idxs
                    )
                end
            else
                b_probs = _normalize_weights_safe(b_weights)
                if isempty(ext_rxs)
                    result[u_idx] = CompiledAutonomousExit(
                        u_idx, :branching, Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[], 0.0,
                        b_rx_idxs, b_dest_idxs, b_probs, b_dists,
                        Int[], Union{Int,Nothing}[], UnivariateDistribution[],
                        false, Any[], Bool[], Any[], Bool[], Dict{Symbol, Float64}(), zero_b_rx_idxs
                    )
                else
                    result[u_idx] = CompiledAutonomousExit(
                        u_idx, :composite, Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[], 0.0,
                        b_rx_idxs, b_dest_idxs, b_probs, b_dists,
                        ext_rxs, ext_dests, ext_dists,
                        any_ext_td, Any[], Bool[], ext_fns, ext_td, any_ext_td ? copy(p_sym) : Dict{Symbol, Float64}(),
                        zero_b_rx_idxs
                    )
                end
            end
        else
            # No @branch on u_idx: check optional `[misc = (dwell = ...)]` tier first (ADR-001/ADR-003)
            any_macro_spec = any(out_rxs) do r_idx
                d_idx = sc.reaction_dests[r_idx]
                d_sym = d_idx === nothing ? nothing : sps_names[d_idx]
                tag = _extract_rx_sellke_tag(adapted.reactions[r_idx].misc)
                (tag !== nothing && haskey(passage_by_tag, tag)) || haskey(passage_by_rx_pair, (u_sym, d_sym))
            end
            if has_any_misc && any_macro_spec
                throw(ArgumentError("Conflicting multi-tier Sellke specification on compartment `$u_sym`: cannot combine `@sellke_network`/`with_sellke` with `[misc = (dwell = ...)]` (ADR-001)."))
            end
            if has_any_misc
                # ADR-001/ADR-003: every exit from u_sym must carry an IDENTICAL `[misc]` dwell spec!
                if any(isnothing, misc_specs) || any(ms -> ms != misc_specs[1], misc_specs)
                    throw(ArgumentError("Disagreeing `[misc = (dwell = ...)]` specifications across exits of compartment `$u_sym`: all exits must share an identical dwell spec (ADR-001/ADR-003)."))
                end
                shared_mspec = misc_specs[1]
                m_rxs = Int[]
                m_dests = Union{Int, Nothing}[]
                m_rates = Float64[]
                for r_idx in out_rxs
                    h_val = _extract_const_float(Symbolics.substitute(sc.per_capita_hazards[r_idx], subs_map))
                    (h_val !== nothing && h_val >= 0.0) ||
                        throw(ArgumentError("Cannot evaluate constant autonomous exit rate for reaction $(adapted.reactions[r_idx].id)."))
                    if h_val > 0.0
                        push!(m_rxs, r_idx)
                        push!(m_dests, sc.reaction_dests[r_idx])
                        push!(m_rates, h_val)
                    end
                end
                if isempty(m_rxs)
                    result[u_idx] = CompiledAutonomousExit(
                        u_idx, :absorbing, Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[], 0.0,
                        Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[],
                        Int[], Union{Int,Nothing}[], UnivariateDistribution[]
                    )
                elseif shared_mspec.dwell === :exponential
                    dists_exp = [Exponential(1.0 / r) for r in m_rates]
                    result[u_idx] = CompiledAutonomousExit(
                        u_idx, :markov, m_rxs, m_dests, m_rates, dists_exp, sum(m_rates),
                        Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[],
                        Int[], Union{Int,Nothing}[], UnivariateDistribution[]
                    )
                else
                    tot_r = sum(m_rates)
                    probs = m_rates ./ tot_r
                    shared_d = _build_misc_dwell_dist(shared_mspec, tot_r)
                    dists_br = UnivariateDistribution[shared_d for _ in m_rxs]
                    result[u_idx] = CompiledAutonomousExit(
                        u_idx, :branching, Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[], 0.0,
                        m_rxs, m_dests, probs, dists_br,
                        Int[], Union{Int,Nothing}[], UnivariateDistribution[]
                    )
                end
                continue
            end

            # Pure :markov or :competing (when any exit has PassageSpec)
            any_spec = false
            any_td = false
            rx_idxs = Int[]
            dest_idxs = Union{Int, Nothing}[]
            rates = Float64[]
            dists = UnivariateDistribution[]
            dist_fns = Any[]
            dist_td = Bool[]
            suppressed_rxs = Int[]

            # Verify every untagged `(:src => :dst)` PassageSpec for `u_sym` binds 1-to-1 to a single
            # structural outgoing reaction (catching counter_species mismatches and duplicate `I --> R` reactions).
            all_out_rxs_u = Int[r_idx for r_idx in eachindex(adapted.reactions) if sc.reaction_sources[r_idx] == u_idx]
            for ((ps_src, ps_dst), _) in passage_by_rx_pair
                ps_src === u_sym || continue
                n_pair_match = 0
                for r_chk in all_out_rxs_u
                    rtag_chk = _extract_rx_sellke_tag(adapted.reactions[r_chk].misc)
                    (rtag_chk !== nothing && haskey(passage_by_tag, rtag_chk)) && continue
                    d_chk = sc.reaction_dests[r_chk]
                    d_sym_chk = d_chk === nothing ? nothing : sps_names[d_chk]
                    d_sym_chk === ps_dst && (n_pair_match += 1)
                end
                if n_pair_match != 1
                    dst_str = ps_dst === nothing ? "∅" : string(ps_dst)
                    throw(ArgumentError("Untagged `PassageSpec` `:$ps_src => $dst_str` matched $n_pair_match outgoing reaction(s) from `$u_sym` (expected exactly 1; check `counter_species` or use tagged `@sellke_network` reactions for parallel edges)."))
                end
            end

            for r_idx in out_rxs
                d_idx = sc.reaction_dests[r_idx]
                d_sym = d_idx === nothing ? nothing : sps_names[d_idx]
                tag = _extract_rx_sellke_tag(adapted.reactions[r_idx].misc)
                pspec = tag !== nothing ? get(passage_by_tag, tag, nothing) : nothing
                if pspec === nothing
                    pspec = get(passage_by_rx_pair, (u_sym, d_sym), nothing)
                end
                if pspec !== nothing
                    d = if pspec.time_dependent
                        try _eval_dist_at(pspec.dist_fn, p_sym, 0.0, true) catch; Exponential(1.0) end
                    else
                        _eval_dist_at(pspec.dist_fn, p_sym, 0.0, false)
                    end
                    if pspec.time_dependent || _dist_has_finite_mass_strict(d)
                        any_spec = true
                        any_td |= pspec.time_dependent
                        push!(rx_idxs, r_idx)
                        push!(dest_idxs, d_idx)
                        push!(dists, d)
                        push!(dist_fns, pspec.dist_fn)
                        push!(dist_td, pspec.time_dependent)
                        m_d = _dist_mean_safe(d)
                        r_d = (isfinite(m_d) && m_d > 0.0) ? (1.0 / max(1e-300, m_d)) : (m_d == 0.0 ? 1e300 : 0.0)
                        push!(rates, r_d)
                    else
                        push!(suppressed_rxs, r_idx)
                    end
                else
                    h_val = _extract_const_float(Symbolics.substitute(sc.per_capita_hazards[r_idx], subs_map))
                    (h_val !== nothing && h_val >= 0.0) ||
                        throw(ArgumentError("Cannot evaluate constant autonomous exit rate for reaction $(adapted.reactions[r_idx].id)."))
                    if h_val > 0.0
                        d_e = Exponential(1.0 / h_val)
                        push!(rx_idxs, r_idx)
                        push!(dest_idxs, d_idx)
                        push!(rates, h_val)
                        push!(dists, d_e)
                        push!(dist_fns, d_e)
                        push!(dist_td, false)
                    end
                end
            end

            if isempty(rx_idxs)
                result[u_idx] = CompiledAutonomousExit(
                    u_idx, :absorbing, Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[], 0.0,
                    Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[],
                    Int[], Union{Int,Nothing}[], UnivariateDistribution[],
                    false, Any[], Bool[], Any[], Bool[], Dict{Symbol, Float64}(), suppressed_rxs
                )
            elseif !any_spec
                result[u_idx] = CompiledAutonomousExit(
                    u_idx, :markov, rx_idxs, dest_idxs, rates, dists, sum(rates),
                    Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[],
                    Int[], Union{Int,Nothing}[], UnivariateDistribution[],
                    false, Any[], Bool[], Any[], Bool[], Dict{Symbol, Float64}(), suppressed_rxs
                )
            else
                result[u_idx] = CompiledAutonomousExit(
                    u_idx, :competing, rx_idxs, dest_idxs, rates, dists, sum(rates),
                    Int[], Union{Int,Nothing}[], Float64[], UnivariateDistribution[],
                    Int[], Union{Int,Nothing}[], UnivariateDistribution[],
                    any_td, dist_fns, dist_td, Any[], Bool[], any_td ? copy(p_sym) : Dict{Symbol, Float64}(),
                    suppressed_rxs
                )
            end
        end
    end

    return result
end

# ---------------------------------------------------------------------------
# Programmatic attachment `with_sellke` with strict mixed-tier conflict check
# ---------------------------------------------------------------------------

"""
    with_sellke(rn::ReactionSystem;
                exits = nothing,
                branches = BranchSpec[],
                species = nothing,
                notes = String[]) -> ReactionSystem

Programmatically attach Sellke passage-time (`PassageSpec`), branching (`BranchSpec`),
or species heterogeneity (`SpeciesSellkeSpec`) metadata to a `ReactionSystem`.

Enforces ADR-001's strict mixed-tier conflict rule: attaching an exit or branch spec for
a compartment that already carries a conflicting spec in `rn` raises an `ArgumentError`
(never silently resolved by precedence).

# Keyword forms
- `exits`: iterable of `(:Src => :Dest) => dist_or_fn` or `(:Src => nothing) => dist_or_fn`
  or `rx_tag::Symbol => PassageSpec`
- `branches`: `BranchSpec` or vector of `BranchSpec`
- `species`: iterable of `:Species => SpeciesSellkeSpec(...)`
"""
function with_sellke(rn::ReactionSystem;
                     exits = nothing,
                     branches = BranchSpec[],
                     species = nothing,
                     notes::Vector{String} = String[])
    existing = get_sellke_metadata(rn)
    rx_specs = existing === nothing ? Dict{Symbol, Any}() : copy(existing.reaction_specs)
    sp_specs = existing === nothing ? Dict{Symbol, Any}() : copy(existing.species_specs)
    all_notes = existing === nothing ? copy(notes) : vcat(existing.notes, notes)

    # Track compartments already configured in `existing` for strict conflict detection
    existing_compartments = Set{Symbol}()
    existing_policy = Dict{Symbol, Symbol}()
    if existing !== nothing
        for (_, v) in existing.reaction_specs
            if v isa PassageSpec && v.source !== :_
                push!(existing_compartments, v.source)
                existing_policy[v.source] = :competing
            elseif v isa BranchSpec
                push!(existing_compartments, v.source)
                existing_policy[v.source] = :branching
            end
        end
    end

    rn_sp_names = Set{Symbol}(_species_symbol(s) for s in Catalyst.species(rn))
    rn_rxs = Catalyst.reactions(rn)
    rn_rx_tags_all = Set{Symbol}()
    for rx in rn_rxs
        if Catalyst.hasmisc(rx)
            tag_r = _extract_rx_sellke_tag(Catalyst.getmisc(rx))
            tag_r !== nothing && push!(rn_rx_tags_all, tag_r)
        end
    end
    counter_syms = Set{Symbol}()
    if existing !== nothing
        for (sp_k, sp_v) in existing.species_specs
            if sp_v isa SpeciesSellkeSpec && sp_v.is_counter
                push!(counter_syms, sp_k)
            end
        end
    end
    if species !== nothing
        for (sp_k, sp_v) in species
            if sp_v isa SpeciesSellkeSpec && sp_v.is_counter
                push!(counter_syms, Symbol(sp_k))
            end
        end
    end
    function _has_matching_single_src_rx(src::Symbol, dst::Union{Symbol, Nothing})::Bool
        for rx in rn_rxs
            length(rx.substrates) == 1 || continue
            _species_symbol(rx.substrates[1]) === src || continue
            if dst === nothing
                isempty(rx.products) && return true
                # Only permit sink reactions whose products consist exclusively of declared counter species
                !isempty(counter_syms) && all(pr -> _species_symbol(pr) in counter_syms, rx.products) && return true
            else
                any(pr -> _species_symbol(pr) === dst, rx.products) && return true
            end
        end
        return false
    end
    new_exit_sources = Set{Symbol}()

    if exits !== nothing
        for (k, val) in exits
            if k isa Pair
                src = Symbol(k.first)
                dst = k.second === nothing ? nothing : Symbol(k.second)
                (src in rn_sp_names) ||
                    throw(ArgumentError("`with_sellke`: unknown source species `$src` (available: $(sort!(collect(rn_sp_names))))."))
                (dst === nothing || dst in rn_sp_names) ||
                    throw(ArgumentError("`with_sellke`: unknown destination species `$dst` (available: $(sort!(collect(rn_sp_names))))."))
                if dst !== nothing && dst in counter_syms
                    throw(ArgumentError("`with_sellke`: destination `$dst` is a declared counter species; attach exit dwells to sink reactions using `(:$src => nothing) => dist`."))
                end
                _has_matching_single_src_rx(src, dst) ||
                    throw(ArgumentError("`with_sellke`: no single-substrate reaction `$src --> $(dst === nothing ? :∅ : dst)` found in `rn`."))
                if src in existing_compartments
                    throw(ArgumentError("Conflicting multi-tier Sellke specification for compartment `$src`: compartment already has `$(existing_policy[src])` metadata attached. Remove duplicate tier specification (ADR-001)."))
                end
                tag = Symbol(:prog_, src, :_to_, dst === nothing ? :sink : dst)
                ps = if val isa PassageSpec
                    if val.source !== :_ && val.source !== src
                        throw(ArgumentError("`with_sellke`: conflicting source in `PassageSpec` (`$(val.source)`) for exit key `$src => $(dst === nothing ? :nothing : dst)`."))
                    end
                    if val.dest !== nothing && val.dest !== dst
                        throw(ArgumentError("`with_sellke`: conflicting destination in `PassageSpec` (`$(val.dest)`) for exit key `$src => $(dst === nothing ? :nothing : dst)`."))
                    end
                    PassageSpec(val.rx_tag === :direct ? tag : val.rx_tag,
                                val.source === :_ ? src : val.source,
                                val.dest === nothing ? dst : val.dest,
                                val.dist_fn, val.param_syms, val.explicit_mean_rate, val.label,
                                val.time_dependent)
                elseif val isa UnivariateDistribution
                    PassageSpec(val; rx_tag = tag, source = src, dest = dst)
                else
                    PassageSpec(val; rx_tag = tag, source = src, dest = dst)
                end
                if haskey(rx_specs, tag)
                    throw(ArgumentError("Duplicate exit specification for `$src --> $dst`."))
                end
                rx_specs[tag] = ps
                push!(new_exit_sources, src)
            elseif k isa Symbol && val isa PassageSpec
                if val.rx_tag !== :direct && val.rx_tag !== k
                    throw(ArgumentError("`with_sellke`: keyed tag `:$k` conflicts with `PassageSpec.rx_tag = :$(val.rx_tag)`. Pass `rx_tag = :$k` or omit `rx_tag`."))
                end
                if val.source !== :_ && !(val.source in rn_sp_names)
                    throw(ArgumentError("`with_sellke`: unknown source species `$(val.source)`."))
                end
                if val.source in existing_compartments
                    throw(ArgumentError("Conflicting multi-tier Sellke specification for compartment `$(val.source)` (ADR-001)."))
                end
                rn_rx_tags = Set{Symbol}()
                tag_src = nothing
                for rx in Catalyst.reactions(rn)
                    if Catalyst.hasmisc(rx)
                        tag_r = _extract_rx_sellke_tag(Catalyst.getmisc(rx))
                        if tag_r !== nothing
                            push!(rn_rx_tags, tag_r)
                            if tag_r === k && length(rx.substrates) == 1
                                tag_src = _species_symbol(rx.substrates[1])
                            end
                        end
                    end
                end
                if !(k in rn_rx_tags)
                    if val.source === :_
                        throw(ArgumentError("`with_sellke`: reaction tag `:$k` not found on any reaction in `rn` (available tags: $(sort!(collect(rn_rx_tags)))). Use `(:Src => :Dest) => dist` for untagged Catalyst systems."))
                    elseif !_has_matching_single_src_rx(val.source, val.dest)
                        throw(ArgumentError("`with_sellke`: reaction tag `:$k` not found and no matching reaction `$(val.source) --> $(val.dest === nothing ? :∅ : val.dest)` exists in `rn`."))
                    end
                    # R25-H10: Reject duplicate unresolved (source, dest) keys across different symbolic tags
                    for (_, prev_v) in rx_specs
                        if prev_v isa PassageSpec && !(prev_v.rx_tag in rn_rx_tags) &&
                           prev_v.source === val.source && prev_v.dest === val.dest
                            dst_str = val.dest === nothing ? "∅" : string(val.dest)
                            throw(ArgumentError("Duplicate unresolved exit specification for `$(val.source) --> $dst_str`."))
                        end
                    end
                end
                eff_src = val.source !== :_ ? val.source : (tag_src === nothing ? :_ : tag_src)
                if eff_src !== :_ && eff_src in existing_compartments
                    throw(ArgumentError("Conflicting multi-tier Sellke specification for compartment `$eff_src` (ADR-001)."))
                end
                if haskey(rx_specs, k)
                    throw(ArgumentError("Duplicate exit specification for tag `:$k`."))
                end
                rebound = val.rx_tag === k ? val :
                    PassageSpec(k, val.source, val.dest, val.dist_fn, val.param_syms,
                                val.explicit_mean_rate, val.label, val.time_dependent)
                rx_specs[k] = rebound
                eff_src !== :_ && push!(new_exit_sources, eff_src)
            else
                throw(ArgumentError("Unsupported `exits` entry `$k => $val`. Use `(:Src => :Dest) => dist_or_fn`."))
            end
        end
    end

    blist = branches isa BranchSpec ? [branches] : collect(BranchSpec, branches)
    for b in blist
        (b.source in rn_sp_names) ||
            throw(ArgumentError("`with_sellke`: unknown `@branch` source species `$(b.source)`."))
        for bi in eachindex(b.dests)
            btag = b.rx_tags[bi]
            bdest = b.dests[bi]
            (bdest === nothing || bdest in rn_sp_names) ||
                throw(ArgumentError("`with_sellke`: unknown `@branch` destination species `$bdest`."))
            if !(btag in rn_rx_tags_all) && !_has_matching_single_src_rx(b.source, bdest)
                throw(ArgumentError("`with_sellke`: `@branch` entry `$(b.source) --> $(bdest === nothing ? :∅ : bdest)` (tag `:$btag`) matches no reaction in `rn`."))
            end
        end
        if b.source in existing_compartments || b.source in new_exit_sources
            throw(ArgumentError("Conflicting multi-tier Sellke specification for compartment `$(b.source)`: cannot combine `exits` and `branches` for the same compartment (ADR-001)."))
        end
        bkey = Symbol(:branch_, b.source)
        if haskey(rx_specs, bkey)
            throw(ArgumentError("Duplicate `@branch` specification for compartment `$(b.source)`."))
        end
        rx_specs[bkey] = b
    end

    if species !== nothing
        for (sp, spec) in species
            sp_sym = Symbol(sp)
            (sp_sym in rn_sp_names) ||
                throw(ArgumentError("`with_sellke`: unknown species `$sp_sym` (available: $(sort!(collect(rn_sp_names))))."))
            if haskey(sp_specs, sp_sym)
                throw(ArgumentError("Conflicting multi-tier species Sellke metadata for `$sp_sym` (ADR-001)."))
            end
            sp_specs[sp_sym] = spec
        end
    end

    return set_sellke_metadata(rn, SellkeSystemMetadata(
        rx_specs, sp_specs, all_notes,
        existing === nothing ? nothing : existing.flow_spec,
        existing === nothing ? Dict{Symbol, Tuple{Float64, Float64}}() : copy(existing.param_bounds),
        existing === nothing ? "" : existing.description,
        existing === nothing ? nothing : existing.interventions,
        existing === nothing ? Dict{Symbol, LineageRule}() : copy(existing.lineage_rules),
    ))
end
