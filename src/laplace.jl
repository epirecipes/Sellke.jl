# ===========================================================================
# Laplace-Transform Susceptibility, Frailty, Network PGF & Renewal Calculus
# ===========================================================================
#
# Replaces the homogeneous Sellke survival map exp(-H) with an arbitrary
# susceptibility Laplace–Stieltjes transform L_A(H) = E[exp(-A H)], a network
# degree PGF G_D(exp(-H)), a bivariate correlated (A, B) trait transform
# Phi(H) = E[B exp(-A H)], or a non-completely-monotone multi-hit threshold
# survival function F_bar_Q(H).

"""
    AbstractSusceptibilityMap

Abstract supertype for generalized Sellke survival maps `H ↦ S(H) / S₀`.
Completely monotone maps correspond via Bernstein's theorem to nonnegative
individual susceptibility frailty `A ~ μ_A` via `L_A(H) = E[exp(-A H)]`;
non-completely-monotone maps (`MultiHitThreshold`) represent cumulative
dose-response / multi-hit infection thresholds.
"""
abstract type AbstractSusceptibilityMap end

"""
    HomogeneousSusceptibility()

Classical homogeneous Sellke survival map `L(H) = exp(-H)` (`A ≡ 1`).
"""
struct HomogeneousSusceptibility <: AbstractSusceptibilityMap end

"""
    GammaFrailty(k::Real; mean_a::Real = 1.0)

Gamma-distributed susceptibility frailty `A ~ Gamma(k, mean_a / k)` (`CV² = 1/k`),
yielding exact power-law incidence `dS/dt = -β * mean_a * S₀ * (S/S₀)^(1 + 1/k) * I`
and exact herd-immunity threshold `HIT = 1 - R₀^(-k / (k + 1))`.
"""
struct GammaFrailty{T<:Real} <: AbstractSusceptibilityMap
    k::T
    mean_a::T
    function GammaFrailty(k::Real; mean_a::Real = 1.0)
        kf, mf = promote(float(k), float(mean_a))
        (_primal_val(kf) > 0 && _primal_val(mf) > 0) ||
            throw(ArgumentError("GammaFrailty requires k > 0 and mean_a > 0; got k=$k, mean_a=$mean_a."))
        return new{typeof(kf)}(kf, mf)
    end
end

"""
    InverseGaussianFrailty(σ2::Real; mean_a::Real = 1.0)

Inverse-Gaussian susceptibility frailty with mean `mean_a` and variance `σ2`:
`L_A(H) = exp((mean_a^2 / σ2) * (1 - sqrt(1 + 2 σ2 H / mean_a)))`.
"""
struct InverseGaussianFrailty{T<:Real} <: AbstractSusceptibilityMap
    σ2::T
    mean_a::T
    function InverseGaussianFrailty(σ2::Real; mean_a::Real = 1.0)
        s2, mf = promote(float(σ2), float(mean_a))
        (_primal_val(s2) > 0 && _primal_val(mf) > 0) ||
            throw(ArgumentError("InverseGaussianFrailty requires σ2 > 0 and mean_a > 0."))
        return new{typeof(s2)}(s2, mf)
    end
end

"""
    TweedieFrailty(p_immune::Real, k::Real; mean_active::Real = 1.0)

Zero-inflated (compound Poisson–Gamma / Tweedie-type) frailty with a completely immune
fraction `p_immune ∈ [0, 1)` (`A = 0`) and remaining active hosts having `Gamma(k, mean_active/k)`
susceptibility: `L_A(H) = p_immune + (1 - p_immune) * (1 + mean_active * H / k)^(-k)`.
"""
struct TweedieFrailty{T<:Real} <: AbstractSusceptibilityMap
    p_immune::T
    k::T
    mean_active::T
    function TweedieFrailty(p_immune::Real, k::Real; mean_active::Real = 1.0)
        p0, kf, ma = promote(float(p_immune), float(k), float(mean_active))
        (0 <= _primal_f64(p0) < 1 && _primal_f64(kf) > 0 && _primal_f64(ma) > 0) ||
            throw(ArgumentError("TweedieFrailty requires 0 <= p_immune < 1, k > 0, mean_active > 0."))
        return new{typeof(p0)}(p0, kf, ma)
    end
end

"""
    AllOrNothingVaccine(coverage::Real, efficacy::Real)

All-or-nothing vaccine model with vaccinated fraction `coverage ∈ [0, 1]` and
protection probability `efficacy ∈ [0, 1]`:
`L_A(H) = v * ε + (1 - v * ε) * exp(-H)`.
"""
struct AllOrNothingVaccine{T<:Real} <: AbstractSusceptibilityMap
    coverage::T
    efficacy::T
    function AllOrNothingVaccine(coverage::Real, efficacy::Real)
        v, e = promote(float(coverage), float(efficacy))
        (0 <= _primal_f64(v) <= 1 && 0 <= _primal_f64(e) <= 1) ||
            throw(ArgumentError("AllOrNothingVaccine requires coverage, efficacy ∈ [0, 1]."))
        return new{typeof(v)}(v, e)
    end
end

"""
    LeakyVaccine(coverage::Real, efficacy::Real)

Leaky vaccine model with vaccinated fraction `coverage ∈ [0, 1]` whose per-exposure
susceptibility is reduced by factor `1 - efficacy`:
`L_A(H) = (1 - v) * exp(-H) + v * exp(-(1 - ε) * H)`.
"""
struct LeakyVaccine{T<:Real} <: AbstractSusceptibilityMap
    coverage::T
    efficacy::T
    function LeakyVaccine(coverage::Real, efficacy::Real)
        v, e = promote(float(coverage), float(efficacy))
        (0 <= _primal_f64(v) <= 1 && 0 <= _primal_f64(e) <= 1) ||
            throw(ArgumentError("LeakyVaccine requires coverage, efficacy ∈ [0, 1]."))
        return new{typeof(v)}(v, e)
    end
end

"""
    DegreePGF(dist::DiscreteUnivariateDistribution)

Annealed degree-as-frailty Laplace transform `L_D(H) = G_D(exp(-H)) = E[exp(-D H)]`
using the degree distribution PGF (treating node degree `D` as a static susceptibility
frailty). Supports `Poisson`, `NegativeBinomial`, `Binomial`, `Geometric`, and
`DiscreteNonParametric` in closed form.

Note: Passing `DegreePGF` to [`laplace_final_size`](@ref) or [`laplace_sellke_ode`](@ref)
solves the annealed degree-as-frailty mean-field model; exact configuration-model bond
percolation additionally uses the excess-degree generating function
[`excess_degree_pgf`](@ref) `G_1(exp(-H))` (Newman 2002; Miller 2011).
"""
struct DegreePGF{D<:DiscreteUnivariateDistribution} <: AbstractSusceptibilityMap
    dist::D
    function DegreePGF(dist::DiscreteUnivariateDistribution)
        (dist isa Poisson || dist isa NegativeBinomial || dist isa Binomial ||
         dist isa Geometric || dist isa DiscreteNonParametric) ||
            throw(ArgumentError("DegreePGF supports Poisson, NegativeBinomial, Binomial, Geometric, and DiscreteNonParametric; got $(typeof(dist))."))
        if dist isa DiscreteNonParametric
            all(x -> x >= 0 && isinteger(x), Distributions.support(dist)) ||
                throw(ArgumentError("DegreePGF DiscreteNonParametric support must consist of non-negative integers."))
        end
        return new{typeof(dist)}(dist)
    end
end

"""
    MultiHitThreshold(dist::ContinuousUnivariateDistribution)

Generalized non-exponential Sellke threshold distribution `Q ~ dist` with survival
map `F_bar_Q(H) = ccdf(dist, H)`. When `dist` has increasing hazard (e.g., `Gamma(k > 1)`
or `Weibull(α > 1)`), `F_bar_Q` is NOT completely monotone and represents cumulative
dose-response / multi-hit infection that no static frailty distribution can replicate.
"""
struct MultiHitThreshold{D<:ContinuousUnivariateDistribution} <: AbstractSusceptibilityMap
    dist::D
    function MultiHitThreshold(dist::ContinuousUnivariateDistribution)
        Distributions.minimum(dist) >= 0.0 ||
            throw(ArgumentError("MultiHitThreshold requires a distribution with non-negative support."))
        return new{typeof(dist)}(dist)
    end
end

"""
    BivariateTraitLaplace

Exact bivariate Laplace–Stieltjes transform for correlated susceptibility–infectivity
traits `(A, B)`:
- `survival_laplace(m, H) = E[exp(-A H)]`
- `infectivity_laplace(m, H) = Φ(H) = E[B exp(-A H)]`
- `infectivity_laplace_deriv(m, H) = Φ'(H) = -E[A B exp(-A H)]`

Constructors:
1. `BivariateTraitLaplace(probs, sus_vals, inf_vals)` — exact discrete `K`-type core-group
   or joint vaccine-susceptibility/infectivity mixture.
2. `BivariateTraitLaplace(; sus_shape, inf_mean = 1.0, corr = 0.5)` — exact correlated
   Gamma–Gamma shared-factor model with `A ~ Gamma(k, 1/k)`, `E[B | A] = inf_mean * (1 - ρ + ρ A)`,
   giving `E[A B] = inf_mean * (1 + ρ / k)` and closed-form `Φ(H)`.
"""
struct BivariateTraitLaplace <: AbstractSusceptibilityMap
    kind::Symbol  # :discrete or :gamma_linear
    probs::Vector{Float64}
    sus_vals::Vector{Float64}
    inf_vals::Vector{Float64}
    sus_shape::Float64
    inf_mean::Float64
    corr::Float64
end

function BivariateTraitLaplace(probs::AbstractVector{<:Real},
                               sus_vals::AbstractVector{<:Real},
                               inf_vals::AbstractVector{<:Real})
    length(probs) == length(sus_vals) == length(inf_vals) && !isempty(probs) ||
        throw(ArgumentError("BivariateTraitLaplace requires non-empty equal-length vectors."))
    ps = Float64.(probs)
    as = Float64.(sus_vals)
    bs = Float64.(inf_vals)
    all(x -> isfinite(x) && x >= 0.0, ps) ||
        throw(ArgumentError("probs must be finite, non-negative, and have positive sum."))
    pmax = maximum(ps)
    pmax > 0.0 ||
        throw(ArgumentError("probs must be finite, non-negative, and have positive sum."))
    (all(x -> isfinite(x) && x >= 0.0, as) && all(x -> isfinite(x) && x >= 0.0, bs)) ||
        throw(ArgumentError("sus_vals and inf_vals must be finite and non-negative."))
    ps ./= pmax
    ps ./= sum(ps)
    return BivariateTraitLaplace(:discrete, ps, as, bs, 0.0, sum(ps .* bs), 0.0)
end

function BivariateTraitLaplace(; sus_shape::Real, inf_mean::Real = 1.0, corr::Real = 0.5)
    k = Float64(sus_shape)
    b = Float64(inf_mean)
    ρ = Float64(corr)
    (isfinite(k) && k > 0.0) || throw(ArgumentError("sus_shape must be finite and > 0."))
    (isfinite(b) && b > 0.0) || throw(ArgumentError("inf_mean must be finite and > 0."))
    (isfinite(ρ) && 0.0 <= ρ <= 1.0) ||
        throw(ArgumentError("corr must lie in [0, 1] for non-negative E[B | A] = inf_mean * (1 - corr + corr * A)."))
    return BivariateTraitLaplace(:gamma_linear, Float64[], Float64[], Float64[], k, b, ρ)
end

# ---------------------------------------------------------------------------
# Core Operators: L(H), L'(H), L''(H), h_eff(H), Var(A | T > t), Bernstein
# ---------------------------------------------------------------------------

"""
    is_completely_monotone(m::AbstractSusceptibilityMap) -> Bool

Bernstein's theorem indicator: `true` if `survival_laplace(m, H)` is completely monotone
(hence representable as the Laplace transform of a nonnegative frailty distribution `A`),
`false` for multi-hit increasing-hazard threshold distributions (`Gamma(k>1)`, `Weibull(α>1)`).
"""
is_completely_monotone(::AbstractSusceptibilityMap) = false
is_completely_monotone(::HomogeneousSusceptibility) = true
is_completely_monotone(::GammaFrailty) = true
is_completely_monotone(::InverseGaussianFrailty) = true
is_completely_monotone(::TweedieFrailty) = true
is_completely_monotone(::AllOrNothingVaccine) = true
is_completely_monotone(::LeakyVaccine) = true
is_completely_monotone(::DegreePGF) = true
is_completely_monotone(::BivariateTraitLaplace) = true
function is_completely_monotone(m::MultiHitThreshold)
    d = m.dist
    d isa Exponential && return true
    if d isa Gamma || d isa Erlang
        return Distributions.shape(d) <= 1.0
    elseif d isa Weibull
        return Distributions.shape(d) <= 1.0
    elseif d isa Distributions.MixtureModel
        ps = Distributions.probs(d)
        cs = Distributions.components(d)
        return all(i -> Float64(ps[i]) <= 0.0 || is_completely_monotone(MultiHitThreshold(cs[i])), eachindex(cs))
    end
    return false
end

"""
    mean_susceptibility(m::AbstractSusceptibilityMap) -> Float64

Return `E[A] = -L'(0)` (for `MultiHitThreshold`, returns the baseline hazard `h_eff(0)`).
"""
mean_susceptibility(::HomogeneousSusceptibility) = 1.0
mean_susceptibility(m::GammaFrailty) = Float64(m.mean_a)
mean_susceptibility(m::InverseGaussianFrailty) = Float64(m.mean_a)
mean_susceptibility(m::TweedieFrailty) = Float64((1 - m.p_immune) * m.mean_active)
mean_susceptibility(m::AllOrNothingVaccine) = Float64(1 - m.coverage * m.efficacy)
mean_susceptibility(m::LeakyVaccine) = Float64(1 - m.coverage * m.efficacy)
mean_susceptibility(m::DegreePGF) = Float64(Distributions.mean(m.dist))
mean_susceptibility(m::MultiHitThreshold) = Float64(Distributions.pdf(m.dist, 0.0))
function mean_susceptibility(m::BivariateTraitLaplace)
    m.kind === :discrete && return sum(m.probs[i] * m.sus_vals[i] for i in eachindex(m.probs))
    return 1.0
end

"""
    mean_infectivity(m::AbstractSusceptibilityMap) -> Float64

Return `E[B]` (defaults to `1.0` for univariate susceptibility maps).
"""
mean_infectivity(::AbstractSusceptibilityMap) = 1.0
mean_infectivity(m::BivariateTraitLaplace) = m.inf_mean

"""
    mean_sus_inf_product(m::AbstractSusceptibilityMap) -> Float64

Return `E[A B] = -Φ'(0)`. For correlated traits, `E[A B] = E[A]E[B] + Cov(A, B)`
directly governs the `R₀` amplification factor.
"""
mean_sus_inf_product(m::AbstractSusceptibilityMap) = mean_susceptibility(m) * mean_infectivity(m)
function mean_sus_inf_product(m::BivariateTraitLaplace)
    if m.kind === :discrete
        return sum(m.probs[i] * m.sus_vals[i] * m.inf_vals[i] for i in eachindex(m.probs))
    end
    return m.inf_mean * (1.0 + m.corr / m.sus_shape)
end

@inline function _log1p_ratio_safe(num::Real, den::Real)
    T = promote_type(typeof(float(num)), typeof(float(den)))
    nf, df = convert(T, num), convert(T, den)
    (nf isa AbstractFloat && nf == 0.0) && return zero(T)
    r = nf / df
    if isfinite(_primal_f64(r)) && _primal_f64(r) > -1.0
        return log1p(r)
    end
    return log(df + nf) - log(df)
end

@inline function _gamma_eff_hazard(mean_a::Real, k::Real, H::Real)
    T = promote_type(typeof(float(mean_a)), typeof(float(k)), typeof(float(H)))
    af, kf, Hf = convert(T, mean_a), convert(T, k), convert(T, H)
    if isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0
        return zero(T)
    elseif Hf isa AbstractFloat && Hf == 0.0
        return af
    end
    u = af * Hf
    up = _primal_f64(u)
    kp = _primal_f64(kf)
    if isfinite(up) && up <= kp
        return af / (one(T) + u / kf)
    end
    r_kh = kf / Hf
    r_khp = _primal_f64(r_kh)
    if isfinite(r_khp) && r_khp <= _primal_f64(af)
        return r_kh / (one(T) + r_kh / af)
    end
    return af / (one(T) + (af / kf) * Hf)
end

@inline function _gamma_d2_factor(mean_a::Real, k::Real, H::Real)
    T = promote_type(typeof(float(mean_a)), typeof(float(k)), typeof(float(H)))
    af, kf, Hf = convert(T, mean_a), convert(T, k), convert(T, H)
    if isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0
        return zero(T)
    end
    h_eff = _gamma_eff_hazard(af, kf, Hf)
    return h_eff * (h_eff + h_eff / kf)
end

@inline function _log1p_prod_ratio_safe(a::Real, H::Real, k::Real)
    T = promote_type(typeof(float(a)), typeof(float(H)), typeof(float(k)))
    af, Hf, kf = convert(T, a), convert(T, H), convert(T, k)
    ap, Hp, kp = _primal_f64(af), _primal_f64(Hf), _primal_f64(kf)
    if (ap == 0.0 && af isa Union{AbstractFloat, Integer}) || (Hp == 0.0 && Hf isa Union{AbstractFloat, Integer})
        return zero(T)
    end
    prod_p = ap * Hp
    if isfinite(prod_p) && (prod_p > 0.0 || ap <= 0.0 || Hp <= 0.0)
        return _log1p_ratio_safe(af * Hf, kf)
    end
    # Avoid differentiating log(subnormal) when a*H underflows by re-associating via /k first
    ak = ap / kp
    if isfinite(ak) && ak > 0.0 && isfinite(ak * Hp) &&
       (kf isa Union{AbstractFloat, Integer} || isfinite(ap / (kp * kp)))
        return log1p((af / kf) * Hf)
    end
    Hk = Hp / kp
    if isfinite(Hk) && Hk > 0.0 && isfinite(ap * Hk) &&
       (kf isa Union{AbstractFloat, Integer} || isfinite(Hp / (kp * kp)))
        return log1p(af * (Hf / kf))
    end
    log_r = log(af) + log(Hf) - log(kf)
    lr_p = _primal_f64(log_r)
    if lr_p > 40.0
        return log_r
    elseif lr_p > 0.0
        return log_r + log1p(exp(-log_r))
    end
    return log1p(exp(log_r))
end

@inline function _binom_pgf_pow(p::Real, Hf::Real, m::Int, ::Type{T}) where {T <: Real}
    m == 0 && return one(T)
    pt = convert(T, p)
    Ht = convert(T, Hf)
    dec = pt * expm1(-Ht)
    if _primal_f64(dec) > -0.5
        return convert(T, exp(m * log1p(dec)))
    end
    base = (one(T) - pt) + pt * exp(-Ht)
    m == 1 && return base
    return _primal_f64(base) > 0.0 ? exp(m * log(base)) : base^m
end

"""
    survival_laplace(m::AbstractSusceptibilityMap, H::Real)

Evaluate the generalized Sellke survival probability `S(H) / S₀ = L_A(H)` (or `F̄_Q(H)`).
"""
survival_laplace(::HomogeneousSusceptibility, H::Real) = exp(-H)
function survival_laplace(m::GammaFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.mean_a), typeof(m.k))
    (isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0) && return zero(T)
    return convert(T, exp(-m.k * _log1p_prod_ratio_safe(m.mean_a, Hf, m.k)))
end
@inline function _ig_log_r(m::InverseGaussianFrailty, Hf::Real)
    log_u = log(2.0) + log(m.σ2) + log(Hf) - log(m.mean_a)
    return 0.5 * (_primal_f64(log_u) > 0.0 ? (log_u + log1p(exp(-log_u))) : log1p(exp(log_u)))
end

function survival_laplace(m::InverseGaussianFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.mean_a), typeof(m.σ2))
    if Hf == zero(Hf) && Hf isa AbstractFloat
        return one(T)
    elseif isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0
        return zero(T)
    elseif _primal_f64(Hf) > 0.0
        log_r = _ig_log_r(m, Hf)
        log_1pr = log_r + log1p(exp(-log_r))
        log_neg_exp = log(2.0) + log(m.mean_a) + log(Hf) - log_1pr
        if _primal_f64(log_neg_exp) > 709.78
            return zero(T)
        end
        return convert(T, exp(-exp(log_neg_exp)))
    end
    r = sqrt(one(T) + 2 * (m.σ2 / m.mean_a) * Hf)
    return convert(T, exp(-2 * (m.mean_a * Hf) / (one(r) + r)))
end
function survival_laplace(m::TweedieFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.p_immune), typeof(m.k), typeof(m.mean_active))
    (isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0) && return convert(T, m.p_immune)
    return convert(T, m.p_immune + (one(m.p_immune) - m.p_immune) * exp(-m.k * _log1p_prod_ratio_safe(m.mean_active, Hf, m.k)))
end
function survival_laplace(m::AllOrNothingVaccine, H::Real)
    p0 = m.coverage * m.efficacy
    return p0 + (one(p0) - p0) * exp(-H)
end
function survival_laplace(m::LeakyVaccine, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.coverage), typeof(m.efficacy))
    av = one(m.efficacy) - m.efficacy
    term2 = (_primal_f64(av) == 0.0 && isinf(_primal_f64(Hf))) ? convert(T, m.coverage) : (m.coverage * exp(-av * Hf))
    return (one(m.coverage) - m.coverage) * exp(-Hf) + term2
end
function survival_laplace(m::DegreePGF, H::Real)
    Hf = float(H)
    d = m.dist
    if d isa Poisson
        λ = Distributions.rate(d)
        return exp(-λ * (-expm1(-Hf)))
    elseif d isa NegativeBinomial
        r, p = Distributions.params(d)
        T = promote_type(typeof(Hf), typeof(float(r)), typeof(float(p)))
        (p isa AbstractFloat && p == 1.0) && return one(T)
        em = -expm1(-Hf)
        return exp(-r * _log1p_ratio_safe((one(p) - p) * em, p))
    elseif d isa Binomial
        n, p = Distributions.params(d)
        T = promote_type(typeof(Hf), typeof(float(p)))
        (n == 0 || (p isa AbstractFloat && p == 0.0)) && return one(T)
        (p isa AbstractFloat && p == 1.0) && return convert(T, exp(-n * Hf))
        return _binom_pgf_pow(p, Hf, n, T)
    elseif d isa Geometric
        p = Distributions.succprob(d)
        q = one(p) - p
        denom = p + q * (-expm1(-Hf))
        return p / denom
    else # DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        T = promote_type(typeof(Hf), float(eltype(xs)), float(eltype(ps)))
        acc = zero(T)
        @inbounds for i in eachindex(xs)
            (ps[i] isa Union{AbstractFloat, Integer} && ps[i] == 0) && continue
            acc += (xs[i] isa Union{AbstractFloat, Integer} && xs[i] == 0) ? convert(T, ps[i]) : (convert(T, ps[i]) * exp(-convert(T, xs[i]) * Hf))
        end
        return acc
    end
end
@inline function _safe_inv_ad(x::T) where {T <: Real}
    xp = _primal_f64(x)
    if x isa AbstractFloat || (1e-150 < abs(xp) < 1e150) || xp == 0.0 || !isfinite(xp)
        return inv(x)
    end
    _, e = frexp(xp)
    s = ldexp(1.0, clamp(-e, -1020, 1020))
    return inv(x * s) * s
end

@inline function _scale_inf_partial(p, slope::Float64)
    if p isa AbstractFloat
        return p == 0.0 ? zero(p) : copysign(typeof(p)(Inf), p * slope)
    elseif hasproperty(p, :value) && hasproperty(p, :partials)
        ps = map(q -> _scale_inf_partial(q, slope), p.partials.values)
        return typeof(p)(_scale_inf_partial(p.value, slope), typeof(p.partials)(ps))
    elseif hasproperty(p, :val) && hasproperty(p, :der)
        return typeof(p)(_scale_inf_partial(p.val, slope), _scale_inf_partial(p.der, slope))
    elseif hasproperty(p, :v) && hasproperty(p, :der)
        return typeof(p)(_scale_inf_partial(p.v, slope), _scale_inf_partial(p.der, slope))
    end
    return p == zero(p) ? zero(p) : copysign(convert(typeof(p), Inf), p * slope)
end

@inline function _scale_partials_safe(v0::Float64, x::T, slope::Float64) where {T <: Real}
    x isa AbstractFloat && return convert(T, v0)
    slope == 0.0 && return convert(T, v0)
    if isfinite(slope)
        return convert(T, v0) + (x - convert(T, _primal_f64(x))) * convert(T, slope)
    end
    if hasproperty(x, :value) && hasproperty(x, :partials)
        ps = map(p -> _scale_inf_partial(p, slope), x.partials.values)
        return T(_scale_partials_safe(v0, x.value, slope), typeof(x.partials)(ps))
    elseif hasproperty(x, :val) && hasproperty(x, :der)
        return T(_scale_partials_safe(v0, x.val, slope), _scale_inf_partial(x.der, slope))
    elseif hasproperty(x, :v) && hasproperty(x, :der)
        return T(_scale_partials_safe(v0, x.v, slope), _scale_inf_partial(x.der, slope))
    end
    return convert(T, v0) + (x - convert(T, _primal_f64(x))) * convert(T, slope)
end

function survival_laplace(m::MultiHitThreshold, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), _dist_partype(m.dist))
    Hp = _primal_f64(Hf)
    Hp < 0.0 && return one(T)
    if Hf isa AbstractFloat && _dist_partype(m.dist) <: AbstractFloat
        return convert(T, _safe_ccdf(m.dist, Float64(Hf)))
    elseif m.dist isa Exponential
        θ = convert(T, Distributions.scale(m.dist))
        HT = convert(T, Hf)
        θp = _primal_f64(θ)
        if Hp == 0.0
            Hf isa AbstractFloat && return one(T)
            return isfinite(inv(θp)) ? convert(T, exp(-_safe_div_ad(HT, θ))) : _scale_partials_safe(1.0, HT, -Inf)
        end
        isinf(Hp) && return zero(T)
        z = _safe_div_ad(HT, θ)
        zp = _primal_f64(z)
        (isinf(zp) || exp(-zp) == 0.0) && return zero(T)
        if _dual_has_inf(z) && !_is_nested_dual(HT) && !_is_nested_dual(θ)
            return _combine_ratio_partials_2(exp(-zp), HT, -zp, Hp, θ, zp, θp, -zp)
        end
        return convert(T, exp(-z))
    elseif m.dist isa Gamma || m.dist isa Erlang
        α = convert(T, Distributions.shape(m.dist))
        θ = convert(T, Distributions.scale(m.dist))
        HT = convert(T, Hf)
        αp = _primal_f64(α)
        θp = _primal_f64(θ)
        if Hp == 0.0
            Hf isa AbstractFloat && return one(T)
            if αp == 1.0
                return isfinite(inv(θp)) ? convert(T, exp(-_safe_div_ad(HT, θ))) :
                       _scale_partials_safe(1.0, HT, -Inf)
            elseif αp < 1.0
                return _scale_partials_safe(1.0, HT, -Inf)
            end
            return one(T)
        end
        isinf(Hp) && return zero(T)
        z = _safe_div_ad(HT, θ)
        zp = _primal_f64(z)
        isinf(zp) && return zero(T)
        log_H = _safe_log_ad(HT)
        log_θ = _safe_log_ad(θ)
        if (_dual_has_inf(z) || _dual_has_inf(log_H) || _dual_has_inf(log_θ)) &&
           !_is_nested_dual(α) && !_is_nested_dual(θ) && !_is_nested_dual(HT)
            q0 = if zp == 0.0
                lp_p = αp * (log(Hp) - log(θp)) - SpecialFunctions.loggamma(αp + 1.0)
                lp_p < -745.1332191019412 ? 1.0 : -expm1(lp_p)
            else
                _safe_ccdf(Gamma(αp, 1.0), zp)
            end
            log_pdf_z = (zp > 0.0 && αp > 100.0) ? (_stirling_log_poisson_pdf_f64(αp, zp) + log(zp)) :
                        (αp * (log(Hp) - log(θp)) - zp - SpecialFunctions.loggamma(αp))
            res = _combine_ratio_partials_2(q0, HT, -1.0, Hp, θ, 1.0, θp, log_pdf_z)
            if !(α isa AbstractFloat) && zp > 0.0 && q0 > 0.0
                lq_α = _gamma_logq_ad(α, convert(T, zp))
                res += convert(T, q0) * (lq_α - convert(T, _primal_f64(lq_α)))
            elseif !(α isa AbstractFloat) && zp == 0.0
                lp_p = αp * (log(Hp) - log(θp)) - SpecialFunctions.loggamma(αp + 1.0)
                fac_α = -((log(Hp) - log(θp)) - SpecialFunctions.digamma(αp + 1.0))
                if fac_α != 0.0
                    res += _scale_partials_log_safe(0.0, fac_α > 0.0 ? α : -α, lp_p + log(abs(fac_α)))
                end
            end
            return res
        elseif zp == 0.0
            log_P = α * (log_H - log_θ) - SpecialFunctions.loggamma(α + one(T))
            lp_p = _primal_f64(log_P)
            lp_p < -1490.0 && return one(T)
            if lp_p < -650.0
                s3 = exp(lp_p / 3.0)
                P_val = ((exp(log_P - convert(T, lp_p)) * s3) * s3) * s3
                return convert(T, one(T) - P_val)
            end
            return convert(T, -expm1(log_P))
        end
        lq = _gamma_logq_ad(α, z)
        exp(_primal_f64(lq)) == 0.0 && return zero(T)
        return convert(T, exp(lq))
    elseif m.dist isa Weibull
        α = convert(T, Distributions.shape(m.dist))
        θ = convert(T, Distributions.scale(m.dist))
        HT = convert(T, Hf)
        αp = _primal_f64(α)
        θp = _primal_f64(θ)
        if Hp == 0.0
            Hf isa AbstractFloat && return one(T)
            if αp == 1.0
                return isfinite(inv(θp)) ? convert(T, exp(-_safe_div_ad(HT, θ))) :
                       _scale_partials_safe(1.0, HT, -Inf)
            elseif αp < 1.0
                return _scale_partials_safe(1.0, HT, -Inf)
            end
            return one(T)
        end
        isinf(Hp) && return zero(T)
        lr = _log_ratio_near(HT, θ)
        u = α * lr
        up = _primal_f64(u)
        exp(-exp(up)) == 0.0 && return zero(T)
        if exp(up) == 0.0
            return _combine_ratio_partials_2(1.0, HT, -1.0, Hp, θ, 1.0, θp, log(αp) + up)
        elseif (_dual_has_inf(lr) || _dual_has_inf(u)) && !_is_nested_dual(α) && !_is_nested_dual(θ) && !_is_nested_dual(HT)
            ez = exp(up)
            q0 = exp(-ez)
            lrp = log(Hp) - log(θp)
            dα = -q0 * ez * lrp
            return _combine_ratio_partials_2(q0, HT, -1.0, Hp, θ, 1.0, θp, log(αp) + up - ez) +
                   _scale_partials_safe(0.0, α, dα)
        end
        return convert(T, exp(-exp(u)))
    elseif m.dist isa LogNormal
        μ_ln = convert(T, m.dist.μ)
        σ_ln = convert(T, m.dist.σ)
        Hp == 0.0 && return one(T)
        isinf(Hp) && return zero(T)
        if _primal_f64(σ_ln) == 0.0
            return Hp < exp(_primal_f64(μ_ln)) ? one(T) : zero(T)
        end
        z_ln = _safe_div_ad(_safe_log_ad(convert(T, Hf)) - μ_ln, σ_ln * convert(T, sqrt(2.0)))
        zp_ln = _primal_f64(z_ln)
        zp_ln < -27.0 && return one(T)
        zp_ln > 27.0 && return zero(T)
        return convert(T, convert(T, 0.5) * SpecialFunctions.erfc(z_ln))
    end
    return convert(T, Distributions.ccdf(m.dist, Hf))
end
function survival_laplace(m::BivariateTraitLaplace, H::Real)
    Hf = float(H)
    if m.kind === :discrete
        acc = zero(Hf)
        @inbounds for i in eachindex(m.probs)
            m.probs[i] == 0.0 && continue
            acc += m.sus_vals[i] == 0.0 ? m.probs[i] : (m.probs[i] * exp(-m.sus_vals[i] * Hf))
        end
        return acc
    end
    return exp(-m.sus_shape * _log1p_ratio_safe(Hf, m.sus_shape))
end

"""
    survival_laplace_deriv(m::AbstractSusceptibilityMap, H::Real)

First derivative `L'(H) = d/dH survival_laplace(m, H) <= 0`.
"""
survival_laplace_deriv(::HomogeneousSusceptibility, H::Real) = -exp(-H)
function survival_laplace_deriv(m::GammaFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.mean_a), typeof(m.k))
    (isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0) && return zero(T)
    if _primal_f64(m.mean_a) > 1.0
        lp = _log1p_prod_ratio_safe(m.mean_a, Hf, m.k)
        return convert(T, -exp(log(convert(T, m.mean_a)) - (m.k + one(m.k)) * lp))
    end
    # R25-M16: Factor as -h_eff(H) * L(H) so Dual AD on tiny mean_a * huge H avoids -(k+1)*H overflow
    return convert(T, -_gamma_eff_hazard(m.mean_a, m.k, Hf) * survival_laplace(m, Hf))
end
function survival_laplace_deriv(m::InverseGaussianFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.mean_a), typeof(m.σ2))
    if Hf == zero(Hf) && Hf isa AbstractFloat
        return -convert(T, m.mean_a)
    elseif isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0
        return zero(T)
    end
    L = survival_laplace(m, Hf)
    _primal_f64(L) == 0.0 && return zero(T)
    return convert(T, -effective_hazard(m, Hf) * L)
end
function survival_laplace_deriv(m::TweedieFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.p_immune), typeof(m.k), typeof(m.mean_active))
    (isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0) && return zero(T)
    lp = _log1p_prod_ratio_safe(m.mean_active, Hf, m.k)
    if _primal_f64(m.mean_active) > 1.0
        return convert(T, -(one(m.p_immune) - m.p_immune) * exp(log(convert(T, m.mean_active)) - (m.k + one(m.k)) * lp))
    end
    return convert(T, -(one(m.p_immune) - m.p_immune) * _gamma_eff_hazard(m.mean_active, m.k, Hf) * exp(-m.k * lp))
end
function survival_laplace_deriv(m::AllOrNothingVaccine, H::Real)
    p0 = m.coverage * m.efficacy
    return -(one(p0) - p0) * exp(-H)
end
function survival_laplace_deriv(m::LeakyVaccine, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.coverage), typeof(m.efficacy))
    av = one(m.efficacy) - m.efficacy
    term2 = (_primal_f64(av) == 0.0 && isinf(_primal_f64(Hf))) ? zero(T) : (m.coverage * av * exp(-av * Hf))
    return -(one(m.coverage) - m.coverage) * exp(-Hf) - term2
end
function survival_laplace_deriv(m::DegreePGF, H::Real)
    Hf = float(H)
    x = exp(-Hf)
    d = m.dist
    if d isa Poisson
        λ = Distributions.rate(d)
        return -λ * x * survival_laplace(m, Hf)
    elseif d isa NegativeBinomial
        r, p = Distributions.params(d)
        T = promote_type(typeof(Hf), typeof(float(r)), typeof(float(p)))
        (p isa AbstractFloat && p == 1.0) && return zero(T)
        q = one(p) - p
        em = -expm1(-Hf)
        denom = p + q * em
        return convert(T, -(r * q * x / denom) * exp(-r * _log1p_ratio_safe(q * em, p)))
    elseif d isa Binomial
        n, p = Distributions.params(d)
        T = promote_type(typeof(Hf), typeof(float(p)))
        (n == 0 || (p isa AbstractFloat && p == 0.0)) && return zero(T)
        (p isa AbstractFloat && p == 1.0) && return convert(T, -n * exp(-n * Hf))
        pt = convert(T, p)
        return convert(T, -n) * pt * exp(-convert(T, Hf)) * _binom_pgf_pow(pt, Hf, n - 1, T)
    elseif d isa Geometric
        p = Distributions.succprob(d)
        q = one(p) - p
        denom = p + q * (-expm1(-Hf))
        return -(p / denom) * (q * x / denom)
    else
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        T = promote_type(typeof(Hf), float(eltype(xs)), float(eltype(ps)))
        acc = zero(T)
        @inbounds for i in eachindex(xs)
            ((ps[i] isa Union{AbstractFloat, Integer} && ps[i] == 0) || (xs[i] isa Union{AbstractFloat, Integer} && xs[i] == 0)) && continue
            acc -= convert(T, ps[i]) * convert(T, xs[i]) * exp(-convert(T, xs[i]) * Hf)
        end
        return acc
    end
end
function survival_laplace_deriv(m::MultiHitThreshold, H::Real)
    d = m.dist
    Hf = float(H)
    Hp = _primal_f64(Hf)
    T = promote_type(typeof(Hf), _dist_partype(d))
    (Hp < 0.0 || isinf(Hp)) && return zero(T)
    HT = convert(T, Hf)
    if d isa Exponential
        θ = Distributions.scale(d)
        θp = _primal_f64(θ)
        θT = convert(T, θ)
        if Hp == 0.0
            Hf isa AbstractFloat && return convert(T, -_safe_inv_ad(θT))
            return isfinite(inv(θp)) ? convert(T, -_safe_inv_ad(θT) * exp(-_safe_div_ad(HT, θT))) :
                   (convert(T, -_safe_inv_ad(θT)) + _scale_partials_safe(0.0, HT, Inf))
        end
        z = _safe_div_ad(HT, θT)
        zp = _primal_f64(z)
        isinf(zp) && return zero(T)
        log_θ = _safe_log_ad(θT)
        if (_dual_has_inf(log_θ) || _dual_has_inf(z)) && !_is_nested_dual(HT) && !_is_nested_dual(θT)
            lpp = -zp - log(θp)
            exp(lpp) == 0.0 && return zero(T)
            v0 = lpp > 709.782712893384 ? -Inf : -exp(lpp)
            return _combine_ratio_partials_2(v0, HT, zp, Hp, θT, 1.0 - zp, θp, lpp)
        end
        lp = -z - log_θ
        lpp = _primal_f64(lp)
        exp(lpp) == 0.0 && return zero(T)
        lpp > 709.782712893384 && return _scale_partials_safe(-Inf, lp, -Inf)
        return convert(T, -exp(lp))
    elseif d isa Gamma || d isa Erlang
        α = Distributions.shape(d)
        θ = Distributions.scale(d)
        αp = _primal_f64(α)
        θp = _primal_f64(θ)
        αT = convert(T, α)
        θT = convert(T, θ)
        if Hp == 0.0
            if αp == 1.0
                Hf isa AbstractFloat && return convert(T, -_safe_inv_ad(θT))
                return isfinite(inv(θp)) ? convert(T, -_safe_inv_ad(θT) * exp(-_safe_div_ad(HT, θT))) :
                       (convert(T, -_safe_inv_ad(θT)) + _scale_partials_safe(0.0, HT, Inf))
            elseif αp == 2.0
                return Hf isa AbstractFloat ? zero(T) :
                       (isfinite(inv(θp)^2) ? convert(T, -_safe_div_ad(_safe_div_ad(HT, θT), θT) * exp(-_safe_div_ad(HT, θT))) :
                        _scale_partials_safe(0.0, HT, -Inf))
            elseif αp > 2.0
                return zero(T)
            elseif αp > 1.0
                return Hf isa AbstractFloat ? zero(T) : _scale_partials_safe(0.0, HT, -Inf)
            else
                return convert(T, -Inf)
            end
        end
        z = _safe_div_ad(HT, θT)
        zp = _primal_f64(z)
        isinf(zp) && return zero(T)
        log_θ = _safe_log_ad(θT)
        log_H = _safe_log_ad(HT)
        if (_dual_has_inf(log_θ) || _dual_has_inf(log_H) || _dual_has_inf(z)) &&
           !_is_nested_dual(αT) && !_is_nested_dual(θT) && !_is_nested_dual(HT)
            lrp = log(Hp) - log(θp)
            lpp = (zp > 0.0 && αp > 100.0) ? (_stirling_log_poisson_pdf_f64(αp, zp) - log(θp)) :
                  ((αp - 1.0) * lrp - zp - log(θp) - SpecialFunctions.loggamma(αp))
            exp(lpp) == 0.0 && return zero(T)
            v0 = lpp > 709.782712893384 ? -Inf : -exp(lpp)
            dα_l = lrp - SpecialFunctions.digamma(αp)
            dα_lin = dα_l == 0.0 ? 0.0 : (-sign(dα_l) * (lpp + log(abs(dα_l)) > 709.782712893384 ? Inf : exp(lpp + log(abs(dα_l)))))
            if zp == 0.0 && αp == 1.0
                res = _combine_ratio_partials_2(v0, HT, 0.0, Hp, θT, 1.0, θp, lpp)
                if !(HT isa AbstractFloat)
                    l_h1 = lpp - log(θp)
                    res += _scale_partials_safe(0.0, HT, l_h1 > 709.782712893384 ? Inf : exp(l_h1))
                end
                return res + _scale_partials_safe(0.0, αT, dα_lin)
            end
            return _combine_ratio_partials_2(v0, HT, -(αp - 1.0 - zp), Hp, θT, -(zp - αp), θp, lpp) +
                   _scale_partials_safe(0.0, αT, dα_lin)
        end
        log_z = zp > 0.0 ? _safe_log_ad(z) : (log_H - log_θ)
        lp = (αp > 100.0 && zp > 0.0) ? (_stirling_log_poisson_pdf_ad(αT, z) - log_θ) :
             ((αT - one(T)) * log_z - z - log_θ - SpecialFunctions.loggamma(αT))
        lpp = _primal_f64(lp)
        exp(lpp) == 0.0 && return zero(T)
        lpp > 709.782712893384 && return _scale_partials_safe(-Inf, lp, -Inf)
        return convert(T, -exp(lp))
    elseif d isa Weibull
        α = Distributions.shape(d)
        θ = Distributions.scale(d)
        αp = _primal_f64(α)
        θp = _primal_f64(θ)
        αT = convert(T, α)
        θT = convert(T, θ)
        if Hp == 0.0
            if αp == 1.0
                Hf isa AbstractFloat && return convert(T, -_safe_inv_ad(θT))
                return isfinite(inv(θp)) ? convert(T, -_safe_inv_ad(θT) * exp(-_safe_div_ad(HT, θT))) :
                       (convert(T, -_safe_inv_ad(θT)) + _scale_partials_safe(0.0, HT, Inf))
            elseif αp == 2.0
                return Hf isa AbstractFloat ? zero(T) :
                       (isfinite(2.0 * inv(θp)^2) ? convert(T, -convert(T, 2.0) * _safe_div_ad(_safe_div_ad(HT, θT), θT)) :
                        _scale_partials_safe(0.0, HT, -Inf))
            elseif αp > 2.0
                return zero(T)
            elseif αp > 1.0
                return Hf isa AbstractFloat ? zero(T) : _scale_partials_safe(0.0, HT, -Inf)
            else
                return convert(T, -Inf)
            end
        end
        lr = _log_ratio_near(HT, θT)
        u = αT * lr
        up = _primal_f64(u)
        up > 8.0 && return zero(T)
        log_θ = _safe_log_ad(θT)
        if (_dual_has_inf(log_θ) || _dual_has_inf(lr)) && !_is_nested_dual(αT) && !_is_nested_dual(θT) && !_is_nested_dual(HT)
            lrp = log(Hp) - log(θp)
            ez = exp(up)
            lpp = log(αp) - log(θp) + (αp - 1.0) * lrp - ez
            exp(lpp) == 0.0 && return zero(T)
            v0 = lpp > 709.782712893384 ? -Inf : -exp(lpp)
            dα_l = 1.0 / αp - lrp * expm1(up)
            res = if αp == 1.0
                _combine_ratio_partials_2(v0, HT, 1.0, θp, θT, -expm1(up), θp, lpp)
            else
                aH_w = -(αp - 1.0 - αp * ez)
                aθ_w = -αp * expm1(up)
                _combine_ratio_partials_2(v0, HT, aH_w, Hp, θT, aθ_w, θp, lpp)
            end
            if !(αT isa AbstractFloat) && dα_l != 0.0
                res += _scale_partials_log_safe(0.0, dα_l > 0.0 ? -αT : αT, lpp + log(abs(dα_l)))
            end
            return res
        end
        ez_t = exp(up) == 0.0 ? zero(T) : exp(u)
        lp = _safe_log_ad(αT) - log_θ + (αT - one(T)) * lr - ez_t
        lpp = _primal_f64(lp)
        exp(lpp) == 0.0 && return zero(T)
        lpp > 709.782712893384 && return _scale_partials_safe(-Inf, lp, -Inf)
        return convert(T, -exp(lp))
    elseif d isa LogNormal
        Hp == 0.0 && return zero(T)
        μ_ln = convert(T, d.μ)
        σ_ln = convert(T, d.σ)
        σ_ln_p = _primal_f64(σ_ln)
        σ_ln_p == 0.0 && return zero(T)
        lh = _safe_log_ad(HT)
        z_ln = _safe_div_ad(lh - μ_ln, σ_ln)
        zp_ln = _primal_f64(z_ln)
        lp_ln_p = -0.5 * zp_ln * zp_ln - log(Hp) - log(σ_ln_p) - 0.5 * log(2π)
        exp(lp_ln_p) == 0.0 && return zero(T)
        if (_dual_has_inf(lh) || _dual_has_inf(z_ln)) && !_is_nested_dual(HT) && !_is_nested_dual(μ_ln) && !_is_nested_dual(σ_ln)
            v0 = lp_ln_p > 709.782712893384 ? -Inf : -exp(lp_ln_p)
            return _lognormal_logpdf_partials(v0, lp_ln_p, true, HT, Hp, μ_ln, σ_ln, σ_ln_p, zp_ln)
        end
        z2_ln = (zp_ln == 0.0 && _dual_has_inf(z_ln)) ? zero(T) : (z_ln * z_ln)
        lp = -convert(T, 0.5) * z2_ln - lh - _safe_log_ad(σ_ln) - convert(T, 0.5 * log(2π))
        _primal_f64(lp) > 709.782712893384 && return _scale_partials_safe(-Inf, lp, -Inf)
        return convert(T, -exp(lp))
    end
    return convert(T, -Distributions.pdf(d, Hf))
end
function survival_laplace_deriv(m::BivariateTraitLaplace, H::Real)
    Hf = float(H)
    if m.kind === :discrete
        acc = zero(Hf)
        @inbounds for i in eachindex(m.probs)
            (m.probs[i] == 0.0 || m.sus_vals[i] == 0.0) && continue
            acc -= m.probs[i] * m.sus_vals[i] * exp(-m.sus_vals[i] * Hf)
        end
        return acc
    end
    return -exp(-(m.sus_shape + 1.0) * _log1p_ratio_safe(Hf, m.sus_shape))
end

# Scale-invariant standard Normal Mills ratio m(z) = φ(z) / Φ̄(z) and excess d(z) = m(z) - z > 0.
# Uses 28-level Laplace continued fraction for z > 8 (zero cancellation, < 1e-21 error) and
# log-domain Gaussian tail for z < -38 (zero erfc 0*Inf).
@inline function _normal_mills_f64(z::Float64)
    if z > 8.0
        cf2 = 0.0
        for k in 28:-1:3
            cf2 = Float64(k) / (z + cf2)
        end
        cf = 2.0 / (z + cf2)
        d_val = inv(z + cf)
        m_val = z + d_val
        log_m = log(z) + log1p(d_val / z)
        return (log_m, m_val, d_val, cf, cf2)
    elseif z < -38.0
        log_m = -0.5 * z * z - 0.5 * log(2π)
        return (log_m, 0.0, -z, 0.0, 0.0)
    else
        log_phi = -0.5 * z * z - 0.5 * log(2π)
        u = z * inv(sqrt(2.0))
        log_surv = z > 0.0 ? (SpecialFunctions.logerfc(u) - log(2.0)) :
                   log(0.5 * SpecialFunctions.erfc(u))
        log_m = log_phi - log_surv
        m_val = exp(log_m)
        return (log_m, m_val, m_val - z, 0.0, 0.0)
    end
end

@inline function _normal_mills_ad(z::T) where {T <: Real}
    zp = _primal_f64(z)
    if zp > 8.0
        cf2 = zero(T)
        for k in 28:-1:3
            cf2 = _safe_div_ad(convert(T, k), z + cf2)
        end
        cf = _safe_div_ad(convert(T, 2.0), z + cf2)
        d_val = _safe_inv_ad(z + cf)
        m_val = z + d_val
        log_m = _safe_log_ad(z) + log1p(_safe_div_ad(d_val, z))
        return (log_m, m_val, d_val, cf)
    elseif zp < -38.0
        log_m = -convert(T, 0.5) * z * z - convert(T, 0.5 * log(2π))
        return (log_m, zero(T), -z, zero(T))
    else
        log_phi = -convert(T, 0.5) * z * z - convert(T, 0.5 * log(2π))
        u = z * convert(T, inv(sqrt(2.0)))
        log_surv = if zp > 0.0
            try
                SpecialFunctions.logerfc(u) - convert(T, log(2.0))
            catch e
                e isa MethodError || rethrow()
                log(convert(T, 0.5) * SpecialFunctions.erfc(u))
            end
        else
            log(convert(T, 0.5) * SpecialFunctions.erfc(u))
        end
        log_m = log_phi - log_surv
        m_val = exp(_primal_f64(log_m)) == 0.0 ? zero(T) : exp(log_m)
        return (log_m, m_val, m_val - z, zero(T))
    end
end

@inline function _lognormal_hazard_slot(pH::Float64, Hp::Float64, pμ::Float64,
                                        pσ::Float64, σp::Float64, zp_ln::Float64,
                                        d_over_σ_fe::Tuple{Float64, Int}, zd_p::Float64,
                                        lhp::Float64)::Float64
    (pH == 0.0 && pμ == 0.0 && pσ == 0.0) && return 0.0
    (isnan(pH) || isnan(pμ) || isnan(pσ)) && return NaN
    if isfinite(pH) && isfinite(pμ) && isfinite(pσ)
        d_lx = _fe_div(_fe_from_f64(pH), _fe_from_f64(Hp))
        d_lσ = _fe_div(_fe_from_f64(pσ), _fe_from_f64(σp))
        d_y = _fe_add(d_lx, _fe_from_f64(-pμ))
        t_y = _fe_mul(d_over_σ_fe, d_y)
        t_σ = _fe_mul(_fe_from_f64(-(1.0 + zd_p)), d_lσ)
        res_fe = _fe_add(_fe_add(t_y, _fe_neg(d_lx)), t_σ)
        return _fe_to_f64(res_fe, lhp)
    end
    return 0.0
end

@inline function _lognormal_hazard_partials(v0::Float64, lhp::Float64,
                                            HT::T, Hp::Float64, μT::T,
                                            σT::T, σp::Float64, zp_ln::Float64,
                                            d_over_σ_fe::Tuple{Float64, Int}, zd_p::Float64) where {T <: Real}
    if hasproperty(HT, :value) && hasproperty(HT, :partials) && HT.value isa Float64 &&
       hasproperty(μT, :value) && hasproperty(μT, :partials) && μT.value isa Float64 &&
       hasproperty(σT, :value) && hasproperty(σT, :partials) && σT.value isa Float64
        ps = map((pH, pμ, pσ) -> _lognormal_hazard_slot(Float64(pH), Hp, Float64(pμ), Float64(pσ), σp, zp_ln, d_over_σ_fe, zd_p, lhp),
                 HT.partials.values, μT.partials.values, σT.partials.values)
        return T(v0, typeof(HT.partials)(ps))
    elseif hasproperty(HT, :val) && hasproperty(HT, :der) && HT.val isa Float64 &&
           hasproperty(μT, :val) && hasproperty(μT, :der) && μT.val isa Float64 &&
           hasproperty(σT, :val) && hasproperty(σT, :der) && σT.val isa Float64
        return T(v0, _lognormal_hazard_slot(Float64(HT.der), Hp, Float64(μT.der), Float64(σT.der), σp, zp_ln, d_over_σ_fe, zd_p, lhp))
    elseif hasproperty(HT, :v) && hasproperty(HT, :der) && HT.v isa Float64 &&
           hasproperty(μT, :v) && hasproperty(μT, :der) && μT.v isa Float64 &&
           hasproperty(σT, :v) && hasproperty(σT, :der) && σT.v isa Float64
        return T(v0, _lognormal_hazard_slot(Float64(HT.der), Hp, Float64(μT.der), Float64(σT.der), σp, zp_ln, d_over_σ_fe, zd_p, lhp))
    end
    return convert(T, v0)
end

@inline function _lognormal_rsv_slot(pH::Float64, Hp::Float64, pμ::Float64,
                                     pσ::Float64, σp::Float64, zp_ln::Float64,
                                     g0_fe::Tuple{Float64, Int}, cz_fe::Tuple{Float64, Int},
                                     cσ_fe::Tuple{Float64, Int}, log_pref_p::Float64)::Float64
    (pH == 0.0 && pμ == 0.0 && pσ == 0.0) && return 0.0
    (isnan(pH) || isnan(pμ) || isnan(pσ)) && return NaN
    if isfinite(pH) && isfinite(pμ) && isfinite(pσ)
        d_lx = _fe_div(_fe_from_f64(pH), _fe_from_f64(Hp))
        d_lσ = _fe_div(_fe_from_f64(pσ), _fe_from_f64(σp))
        d_y = _fe_add(d_lx, _fe_from_f64(-pμ))
        d_z = _fe_add(_fe_div(d_y, _fe_from_f64(σp)), _fe_mul(_fe_from_f64(-zp_ln), d_lσ))
        t_z = _fe_mul(cz_fe, d_z)
        t_H = _fe_mul(_fe_mul(_fe_from_f64(-2.0), g0_fe), d_lx)
        t_σ = _fe_mul(cσ_fe, d_lσ)
        res_fe = _fe_add(_fe_add(t_z, t_H), t_σ)
        return _fe_to_f64(res_fe, log_pref_p)
    end
    return 0.0
end

@inline function _lognormal_rsv_partials(v0::Float64, log_pref_p::Float64,
                                         HT::T, Hp::Float64, μT::T,
                                         σT::T, σp::Float64, zp_ln::Float64,
                                         g0_fe::Tuple{Float64, Int}, cz_fe::Tuple{Float64, Int},
                                         cσ_fe::Tuple{Float64, Int}) where {T <: Real}
    if hasproperty(HT, :value) && hasproperty(HT, :partials) && HT.value isa Float64 &&
       hasproperty(μT, :value) && hasproperty(μT, :partials) && μT.value isa Float64 &&
       hasproperty(σT, :value) && hasproperty(σT, :partials) && σT.value isa Float64
        ps = map((pH, pμ, pσ) -> _lognormal_rsv_slot(Float64(pH), Hp, Float64(pμ), Float64(pσ), σp, zp_ln, g0_fe, cz_fe, cσ_fe, log_pref_p),
                 HT.partials.values, μT.partials.values, σT.partials.values)
        return T(v0, typeof(HT.partials)(ps))
    elseif hasproperty(HT, :val) && hasproperty(HT, :der) && HT.val isa Float64 &&
           hasproperty(μT, :val) && hasproperty(μT, :der) && μT.val isa Float64 &&
           hasproperty(σT, :val) && hasproperty(σT, :der) && σT.val isa Float64
        return T(v0, _lognormal_rsv_slot(Float64(HT.der), Hp, Float64(μT.der), Float64(σT.der), σp, zp_ln, g0_fe, cz_fe, cσ_fe, log_pref_p))
    elseif hasproperty(HT, :v) && hasproperty(HT, :der) && HT.v isa Float64 &&
           hasproperty(μT, :v) && hasproperty(μT, :der) && μT.v isa Float64 &&
           hasproperty(σT, :v) && hasproperty(σT, :der) && σT.v isa Float64
        return T(v0, _lognormal_rsv_slot(Float64(HT.der), Hp, Float64(μT.der), Float64(σT.der), σp, zp_ln, g0_fe, cz_fe, cσ_fe, log_pref_p))
    end
    return convert(T, v0)
end

@inline function _lognormal_rsv_asym_slot(pH::Float64, Hp::Float64, pμ::Float64,
                                          pσ::Float64, σp::Float64, yp_ln::Float64,
                                          np::Float64, sc1_fe::Tuple{Float64, Int},
                                          sc2_fe::Tuple{Float64, Int})::Float64
    (pH == 0.0 && pμ == 0.0 && pσ == 0.0) && return 0.0
    (isnan(pH) || isnan(pμ) || isnan(pσ)) && return NaN
    if isfinite(pH) && isfinite(pμ) && isfinite(pσ)
        d_lx = _fe_div(_fe_from_f64(pH), _fe_from_f64(Hp))
        d_lσ = _fe_div(_fe_from_f64(pσ), _fe_from_f64(σp))
        d_y = _fe_add(d_lx, _fe_from_f64(-pμ))
        dt1_in = _fe_add(d_y, _fe_mul(_fe_from_f64(-2.0 * np), _fe_add(d_lx, d_lσ)))
        dt1 = _fe_mul(sc1_fe, dt1_in)
        c2_y = inv(yp_ln + 1.0) - 2.0 / yp_ln
        dt2_in = _fe_add(_fe_mul(_fe_from_f64(c2_y), d_y), _fe_mul(_fe_from_f64(-2.0), d_lx))
        dt2 = _fe_mul(sc2_fe, dt2_in)
        return _fe_to_f64(_fe_add(dt1, dt2), 0.0)
    end
    return 0.0
end

@inline function _lognormal_rsv_asym_partials(v0::Float64, HT::T, Hp::Float64, μT::T,
                                              σT::T, σp::Float64, yp_ln::Float64,
                                              np::Float64, sc1_fe::Tuple{Float64, Int},
                                              sc2_fe::Tuple{Float64, Int}) where {T <: Real}
    if hasproperty(HT, :value) && hasproperty(HT, :partials) && HT.value isa Float64 &&
       hasproperty(μT, :value) && hasproperty(μT, :partials) && μT.value isa Float64 &&
       hasproperty(σT, :value) && hasproperty(σT, :partials) && σT.value isa Float64
        ps = map((pH, pμ, pσ) -> _lognormal_rsv_asym_slot(Float64(pH), Hp, Float64(pμ), Float64(pσ), σp, yp_ln, np, sc1_fe, sc2_fe),
                 HT.partials.values, μT.partials.values, σT.partials.values)
        return T(v0, typeof(HT.partials)(ps))
    elseif hasproperty(HT, :val) && hasproperty(HT, :der) && HT.val isa Float64 &&
           hasproperty(μT, :val) && hasproperty(μT, :der) && μT.val isa Float64 &&
           hasproperty(σT, :val) && hasproperty(σT, :der) && σT.val isa Float64
        return T(v0, _lognormal_rsv_asym_slot(Float64(HT.der), Hp, Float64(μT.der), Float64(σT.der), σp, yp_ln, np, sc1_fe, sc2_fe))
    elseif hasproperty(HT, :v) && hasproperty(HT, :der) && HT.v isa Float64 &&
           hasproperty(μT, :v) && hasproperty(μT, :der) && μT.v isa Float64 &&
           hasproperty(σT, :v) && hasproperty(σT, :der) && σT.v isa Float64
        return T(v0, _lognormal_rsv_asym_slot(Float64(HT.der), Hp, Float64(μT.der), Float64(σT.der), σp, yp_ln, np, sc1_fe, sc2_fe))
    end
    return convert(T, v0)
end

# Second derivative L''(H) (for exact Var(A | T > t))
function _survival_laplace_d2(m::HomogeneousSusceptibility, H::Real)
    return exp(-H)
end
function _survival_laplace_d2(m::GammaFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.mean_a), typeof(m.k))
    (isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0) && return zero(T)
    return convert(T, _gamma_d2_factor(m.mean_a, m.k, Hf) * exp(-m.k * _log1p_prod_ratio_safe(m.mean_a, Hf, m.k)))
end
function _survival_laplace_d2(m::InverseGaussianFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.mean_a), typeof(m.σ2))
    if Hf == zero(Hf) && Hf isa AbstractFloat
        return convert(T, m.mean_a)^2 + convert(T, m.σ2)
    elseif isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0
        return zero(T)
    end
    L = survival_laplace(m, Hf)
    _primal_f64(L) == 0.0 && return zero(T)
    heff = effective_hazard(m, Hf)
    v_rem = remaining_susceptibility_var(m, Hf)
    return convert(T, (heff * heff + v_rem) * L)
end
function _survival_laplace_d2(m::TweedieFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.p_immune), typeof(m.k), typeof(m.mean_active))
    (isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0) && return zero(T)
    return convert(T, (one(m.p_immune) - m.p_immune) * _gamma_d2_factor(m.mean_active, m.k, Hf) *
           exp(-m.k * _log1p_prod_ratio_safe(m.mean_active, Hf, m.k)))
end
function _survival_laplace_d2(m::AllOrNothingVaccine, H::Real)
    p0 = m.coverage * m.efficacy
    return (one(p0) - p0) * exp(-H)
end
function _survival_laplace_d2(m::LeakyVaccine, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.coverage), typeof(m.efficacy))
    av = one(m.efficacy) - m.efficacy
    term2 = (_primal_f64(av) == 0.0 && isinf(_primal_f64(Hf))) ? zero(T) : (m.coverage * av^2 * exp(-av * Hf))
    return (one(m.coverage) - m.coverage) * exp(-Hf) + term2
end
function _survival_laplace_d2(m::DegreePGF, H::Real)
    Hf = float(H)
    x = exp(-Hf)
    d = m.dist
    if d isa Poisson
        λ = Distributions.rate(d)
        L = survival_laplace(m, Hf)
        return (λ * x + (λ * x)^2) * L
    elseif d isa NegativeBinomial
        r, p = Distributions.params(d)
        T = promote_type(typeof(Hf), typeof(float(r)), typeof(float(p)))
        (p isa AbstractFloat && p == 1.0) && return zero(T)
        q = one(p) - p
        em = -expm1(-Hf)
        denom = p + q * em
        L = exp(-r * _log1p_ratio_safe(q * em, p))
        heff = r * q * x / denom
        var_rem = r * q * x / (denom * denom)
        return convert(T, (heff^2 + var_rem) * L)
    elseif d isa Binomial
        n, p = Distributions.params(d)
        T = promote_type(typeof(Hf), typeof(float(p)))
        (n == 0 || (p isa AbstractFloat && p == 0.0)) && return zero(T)
        nf = float(n)
        (p isa AbstractFloat && p == 1.0) && return convert(T, (nf * nf) * exp(-nf * Hf))
        L = _binom_pgf_pow(p, Hf, n, T)
        heff = effective_hazard(m, Hf)
        var_rem = remaining_susceptibility_var(m, Hf)
        return convert(T, (heff^2 + var_rem) * L)
    elseif d isa Geometric
        p = Distributions.succprob(d)
        q = one(p) - p
        denom = p + q * (-expm1(-Hf))
        L = p / denom
        heff = q * x / denom
        var_rem = (q / denom) * (x / denom)
        return (heff^2 + var_rem) * L
    else
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        T = promote_type(typeof(Hf), float(eltype(xs)), float(eltype(ps)))
        acc = zero(T)
        @inbounds for i in eachindex(xs)
            ((ps[i] isa Union{AbstractFloat, Integer} && ps[i] == 0) || (xs[i] isa Union{AbstractFloat, Integer} && xs[i] == 0)) && continue
            xi = convert(T, xs[i])
            acc += convert(T, ps[i]) * (xi * xi) * exp(-xi * Hf)
        end
        return acc
    end
end
function _survival_laplace_d2(m::BivariateTraitLaplace, H::Real)
    Hf = float(H)
    if m.kind === :discrete
        acc = zero(Hf)
        @inbounds for i in eachindex(m.probs)
            (m.probs[i] == 0.0 || m.sus_vals[i] == 0.0) && continue
            acc += m.probs[i] * m.sus_vals[i]^2 * exp(-m.sus_vals[i] * Hf)
        end
        return acc
    end
    k = m.sus_shape
    return _gamma_d2_factor(one(k), k, Hf) * exp(-k * _log1p_ratio_safe(Hf, k))
end

"""
    infectivity_laplace(m::AbstractSusceptibilityMap, H::Real)

Tilted remaining infectivity transform `Φ(H) = E[B exp(-A H)]`.
For univariate susceptibility maps (`B ≡ 1`), `Φ(H) = survival_laplace(m, H)`.
"""
infectivity_laplace(m::AbstractSusceptibilityMap, H::Real) = survival_laplace(m, H)
function infectivity_laplace(m::BivariateTraitLaplace, H::Real)
    Hf = float(H)
    if m.kind === :discrete
        acc = zero(Hf)
        @inbounds for i in eachindex(m.probs)
            m.probs[i] == 0.0 && continue
            acc += m.sus_vals[i] == 0.0 ? (m.probs[i] * m.inf_vals[i]) : (m.probs[i] * m.inf_vals[i] * exp(-m.sus_vals[i] * Hf))
        end
        return acc
    end
    k = m.sus_shape
    lg = _log1p_ratio_safe(Hf, k)
    return m.inf_mean * ((1.0 - m.corr) * exp(-k * lg) + m.corr * exp(-(k + 1.0) * lg))
end

"""
    infectivity_laplace_deriv(m::AbstractSusceptibilityMap, H::Real)

Derivative `Φ'(H) = -E[A B exp(-A H)]`.
"""
infectivity_laplace_deriv(m::AbstractSusceptibilityMap, H::Real) = survival_laplace_deriv(m, H)
function infectivity_laplace_deriv(m::BivariateTraitLaplace, H::Real)
    Hf = float(H)
    if m.kind === :discrete
        acc = zero(Hf)
        @inbounds for i in eachindex(m.probs)
            (m.probs[i] == 0.0 || m.sus_vals[i] == 0.0) && continue
            acc -= m.probs[i] * m.sus_vals[i] * m.inf_vals[i] * exp(-m.sus_vals[i] * Hf)
        end
        return acc
    end
    k = m.sus_shape
    lg = _log1p_ratio_safe(Hf, k)
    term_corr = (m.corr isa AbstractFloat && m.corr == 0.0) ? zero(Hf) : (m.corr * _gamma_d2_factor(one(k), k, Hf) * exp(-k * lg))
    return -m.inf_mean * ((1.0 - m.corr) * exp(-(k + 1.0) * lg) + term_corr)
end

"""
    excess_degree_pgf(m::DegreePGF, H::Real)

Excess-degree generating function `G_1(exp(-H)) = G_0'(exp(-H)) / E[D] = exp(H) * (-L_D'(H)) / E[D]`
governing secondary transmission along an already-traversed edge in a configuration-model network.
"""
function excess_degree_pgf(m::DegreePGF, H::Real)
    μ = Distributions.mean(m.dist)
    _primal_f64(μ) > 0.0 || throw(DomainError(μ, "Degree distribution must have positive mean for excess_degree_pgf."))
    Hf = float(H)
    d = m.dist
    if d isa Poisson
        λ = Distributions.rate(d)
        return exp(-λ * (-expm1(-Hf)))
    elseif d isa NegativeBinomial
        r, p = Distributions.params(d)
        T = promote_type(typeof(Hf), typeof(float(r)), typeof(float(p)))
        (p isa AbstractFloat && p == 1.0) && return one(T)
        em = -expm1(-Hf)
        return convert(T, exp(-(r + 1) * _log1p_ratio_safe((one(p) - p) * em, p)))
    elseif d isa Binomial
        n, p = Distributions.params(d)
        T = promote_type(typeof(Hf), typeof(float(p)))
        n >= 1 || return zero(T)
        (n == 1 || (p isa AbstractFloat && p == 0.0)) && return one(T)
        (p isa AbstractFloat && p == 1.0) && return convert(T, exp(-(n - 1) * Hf))
        return _binom_pgf_pow(p, Hf, n - 1, T)
    elseif d isa Geometric
        p = Distributions.succprob(d)
        q = one(p) - p
        return (p / (p + q * (-expm1(-Hf))))^2
    else
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        T = promote_type(typeof(Hf), float(eltype(xs)), float(eltype(ps)), typeof(float(μ)))
        acc = zero(T)
        @inbounds for i in eachindex(xs)
            k = xs[i]
            if _primal_f64(k) >= 1.0 && !_is_exact_zero_weight(ps[i])
                kt = convert(T, k)
                acc += (k isa Union{AbstractFloat, Integer} && k == 1) ? convert(T, ps[i]) : (convert(T, ps[i]) * kt * exp(-(kt - one(T)) * Hf))
            end
        end
        return acc / convert(T, μ)
    end
end

"""
    effective_hazard(m::AbstractSusceptibilityMap, H::Real)

Population-level effective selection hazard `h_eff(H) = -d/dH log L(H) = -L'(H) / L(H)`.
For frailty models, `h_eff(H) = E[A | T > t]` is non-increasing in `H`.
For increasing-hazard `MultiHitThreshold` models, `h_eff(H)` increases with `H`.
"""
function effective_hazard(m::AbstractSusceptibilityMap, H::Real)
    L = survival_laplace(m, H)
    _primal_f64(L) > 0.0 ? -survival_laplace_deriv(m, H) / L : zero(float(H))
end
effective_hazard(::HomogeneousSusceptibility, H::Real) = one(float(H))
effective_hazard(m::GammaFrailty, H::Real) = _gamma_eff_hazard(m.mean_a, m.k, H)
function effective_hazard(m::InverseGaussianFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.mean_a), typeof(m.σ2))
    if Hf == zero(Hf) && Hf isa AbstractFloat
        return convert(T, m.mean_a)
    elseif isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0
        return zero(T)
    elseif _primal_f64(Hf) > 0.0
        log_r = _ig_log_r(m, Hf)
        return convert(T, exp(log(m.mean_a) - log_r))
    end
    return convert(T, m.mean_a / sqrt(one(T) + 2 * (m.σ2 / m.mean_a) * Hf))
end
function _tweedie_active_prob(m::TweedieFrailty, Hf::Real)
    T = promote_type(typeof(Hf), typeof(m.p_immune), typeof(m.k), typeof(m.mean_active))
    if m.p_immune isa AbstractFloat && m.p_immune <= 0.0
        return one(T)
    elseif isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0
        return zero(T)
    elseif _primal_f64(m.p_immune) > 0.0
        log_r = log(one(m.p_immune) - m.p_immune) - m.k * _log1p_prod_ratio_safe(m.mean_active, Hf, m.k) - log(m.p_immune)
        if _primal_f64(log_r) >= 0.0
            return convert(T, one(log_r) / (one(log_r) + exp(-log_r)))
        else
            er = exp(log_r)
            return convert(T, er / (one(log_r) + er))
        end
    else
        L_act = exp(-m.k * _log1p_prod_ratio_safe(m.mean_active, Hf, m.k))
        _primal_f64(L_act) == 0.0 && return zero(T)
        w_act = (one(m.p_immune) - m.p_immune) * L_act
        return convert(T, w_act / (m.p_immune + w_act))
    end
end
function effective_hazard(m::TweedieFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.p_immune), typeof(m.k), typeof(m.mean_active))
    h_act = convert(T, _gamma_eff_hazard(m.mean_active, m.k, Hf))
    if m.p_immune isa AbstractFloat && m.p_immune <= 0.0
        return h_act
    end
    return _tweedie_active_prob(m, Hf) * h_act
end
function effective_hazard(m::MultiHitThreshold, H::Real)
    d = m.dist
    Hf = float(H)
    Hp = _primal_f64(Hf)
    T = promote_type(typeof(Hf), _dist_partype(d))
    Hp < 0.0 && return zero(T)
    if d isa Exponential
        return convert(T, _safe_inv_ad(convert(T, Distributions.scale(d))))
    elseif d isa Weibull
        α, θ = Distributions.shape(d), Distributions.scale(d)
        αp = _primal_f64(α)
        αT = convert(T, α)
        θT = convert(T, θ)
        HT = convert(T, Hf)
        if Hp <= 0.0
            if αp == 1.0
                return convert(T, _safe_inv_ad(θT))
            elseif αp > 1.0
                return αp == 2.0 ? (Hf isa AbstractFloat ? zero(T) :
                       (isfinite(2.0 * inv(_primal_f64(θ))^2) ? convert(T, convert(T, 2.0) * _safe_div_ad(_safe_div_ad(HT, θT), θT)) :
                        _scale_partials_safe(0.0, HT, Inf))) : zero(T)
            else
                return convert(T, Inf)
            end
        elseif isinf(Hp) && Hp > 0.0
            if αp == 1.0
                return convert(T, _safe_inv_ad(θT))
            elseif αp > 1.0
                return convert(T, Inf)
            else
                return zero(T)
            end
        end
        log_θ = _safe_log_ad(θT)
        log_H = _safe_log_ad(HT)
        if (_dual_has_inf(log_θ) || _dual_has_inf(log_H)) && !_is_nested_dual(αT) && !_is_nested_dual(θT) && !_is_nested_dual(HT)
            θp = _primal_f64(θT)
            lrp = log(Hp) - log(θp)
            lhp = log(αp) - log(θp) + (αp - 1.0) * lrp
            exp(lhp) == 0.0 && return zero(T)
            v0 = lhp > 709.782712893384 ? Inf : exp(lhp)
            dα_l = 1.0 / αp + lrp
            dα_lin = dα_l == 0.0 ? 0.0 : (sign(dα_l) * (lhp + log(abs(dα_l)) > 709.782712893384 ? Inf : exp(lhp + log(abs(dα_l)))))
            return _combine_ratio_partials_2(v0, HT, αp - 1.0, Hp, θT, -αp, θp, lhp) +
                   _scale_partials_safe(0.0, αT, dα_lin)
        end
        lh = _safe_log_ad(αT) - log_θ + (αT - one(T)) * _log_ratio_near(HT, θT)
        lhp = _primal_f64(lh)
        exp(lhp) == 0.0 && return zero(T)
        lhp > 709.782712893384 && return _scale_partials_safe(Inf, lh, Inf)
        return convert(T, exp(lh))
    elseif d isa Gamma || d isa Erlang
        α, θ = Distributions.shape(d), Distributions.scale(d)
        αp = _primal_f64(α)
        αT = convert(T, α)
        θT = convert(T, θ)
        HT = convert(T, Hf)
        if Hp <= 0.0
            if αp == 1.0
                return convert(T, _safe_inv_ad(θT))
            elseif αp == 2.0
                return Hf isa AbstractFloat ? zero(T) :
                       (isfinite(inv(_primal_f64(θ))^2) ? convert(T, _safe_div_ad(_safe_div_ad(HT, θT), θT + HT)) :
                        _scale_partials_safe(0.0, HT, Inf))
            end
            return αp > 1.0 ? zero(T) : convert(T, Inf)
        elseif isinf(Hp) && Hp > 0.0
            return convert(T, _safe_inv_ad(θT))
        end
        # R27-M9: Exact cancellation-free fast paths for shape 1 & 2 and scaled incomplete-gamma ratio R(z)
        if αp == 1.0 && α isa Union{AbstractFloat, Integer}
            return convert(T, _safe_inv_ad(θT))
        elseif αp == 2.0 && α isa Union{AbstractFloat, Integer}
            θp = _primal_f64(θ)
            log_H = _safe_log_ad(HT)
            log_θ = _safe_log_ad(θT)
            if (_dual_has_inf(log_H) || _dual_has_inf(log_θ)) && !_is_nested_dual(HT) && !_is_nested_dual(θT)
                lhp = Hp <= θp ? (log(Hp) - 2.0 * log(θp) - log1p(Hp / θp)) : (-log(θp) - log1p(θp / Hp))
                exp(lhp) == 0.0 && return zero(T)
                v0 = lhp > 709.782712893384 ? Inf : exp(lhp)
                aH = Hp <= θp ? inv(1.0 + Hp / θp) : ((θp / Hp) / (1.0 + θp / Hp))
                aθ = -(1.0 + aH)
                return _combine_ratio_partials_2(v0, HT, aH, Hp, θT, aθ, θp, lhp)
            end
            lh = Hp <= θp ? (log_H - convert(T, 2.0) * log_θ - log1p(_safe_div_ad(HT, θT))) :
                            (-log_θ - log1p(_safe_div_ad(θT, HT)))
            lhp = _primal_f64(lh)
            exp(lhp) == 0.0 && return zero(T)
            lhp > 709.782712893384 && return _scale_partials_safe(Inf, lh, Inf)
            return convert(T, exp(lh))
        end
        z = _safe_div_ad(HT, θT)
        zp = _primal_f64(z)
        if isinf(zp) && zp > 0.0
            return convert(T, _safe_inv_ad(θT))
        elseif zp == 0.0
            log_H = _safe_log_ad(HT)
            log_θ = _safe_log_ad(θT)
            if (_dual_has_inf(log_H) || _dual_has_inf(log_θ)) && !_is_nested_dual(αT) && !_is_nested_dual(θT) && !_is_nested_dual(HT)
                θp = _primal_f64(θT)
                lrp = log(Hp) - log(θp)
                lp_P = αp * lrp - SpecialFunctions.loggamma(αp + 1.0)
                log_Q = lp_P < -745.1332191019412 ? 0.0 : (lp_P > -0.6931471805599453 ? log(-expm1(lp_P)) : log1p(-exp(lp_P)))
                lhp = (αp - 1.0) * lrp - log(θp) - SpecialFunctions.loggamma(αp) - log_Q
                exp(lhp) == 0.0 && return zero(T)
                v0 = lhp > 709.782712893384 ? Inf : exp(lhp)
                log_hH = αp * lrp - SpecialFunctions.loggamma(αp) - log_Q
                hH0 = log_hH < -745.1332191019412 ? 0.0 : exp(log_hH)
                aH = (αp - 1.0) + hH0
                aθ = -(1.0 + aH)
                res = _combine_ratio_partials_2(v0, HT, aH, Hp, θT, aθ, θp, lhp)
                if !(αT isa AbstractFloat)
                    pq_ratio = (lp_P < -745.1332191019412 || !isfinite(log_Q)) ? 0.0 : exp(lp_P - log_Q)
                    dα_l = (lrp - SpecialFunctions.digamma(αp)) + pq_ratio * (lrp - SpecialFunctions.digamma(αp + 1.0))
                    if dα_l != 0.0
                        res += _scale_partials_log_safe(0.0, dα_l > 0.0 ? αT : -αT, lhp + log(abs(dα_l)))
                    end
                end
                return res
            end
            log_P = αT * (log_H - log_θ) - SpecialFunctions.loggamma(αT + one(T))
            log_Q = _log1mexp_ad(log_P)
            lh = (αT - one(T)) * (log_H - log_θ) - log_θ - SpecialFunctions.loggamma(αT) - log_Q
            lhp = _primal_f64(lh)
            exp(lhp) == 0.0 && return zero(T)
            lhp > 709.782712893384 && return _scale_partials_safe(Inf, lh, Inf)
            return convert(T, exp(lh))
        elseif isinteger(αp) && 2.0 <= αp <= 25.0 && α isa Union{AbstractFloat, Integer} && zp > 1.0
            k_int = Int(αp)
            inv_z = _safe_div_ad(θT, HT)
            R_val = one(T)
            term = one(T)
            for m_i in 1:(k_int - 1)
                term *= convert(T, k_int - m_i) * inv_z
                R_val += term
            end
            lh = -_safe_log_ad(θT) - log(R_val)
            lhp = _primal_f64(lh)
            exp(lhp) == 0.0 && return zero(T)
            lhp > 709.782712893384 && return _scale_partials_safe(Inf, lh, Inf)
            return convert(T, exp(lh))
        elseif zp > max(50.0, 15.0 * abs(αp))
            inv_z = _safe_div_ad(θT, HT)
            R_val = one(T)
            term = one(T)
            for m_i in 1:18
                nxt = term * (αT - convert(T, m_i)) * inv_z
                if m_i > 1 && abs(_primal_f64(nxt)) > abs(_primal_f64(term))
                    break
                end
                term = nxt
                R_val += term
                _dual_abs_le(term, 1e-16 * abs(_primal_f64(R_val))) && break
            end
            lh = -_safe_log_ad(θT) - log(R_val)
            lhp = _primal_f64(lh)
            exp(lhp) == 0.0 && return zero(T)
            lhp > 709.782712893384 && return _scale_partials_safe(Inf, lh, Inf)
            return convert(T, exp(lh))
        end
        log_θ = _safe_log_ad(θT)
        log_H = _safe_log_ad(HT)
        if (_dual_has_inf(log_θ) || _dual_has_inf(log_H) || _dual_has_inf(z)) && zp > 0.0 &&
           !_is_nested_dual(αT) && !_is_nested_dual(θT) && !_is_nested_dual(HT)
            θp = _primal_f64(θT)
            lp1 = αp > 100.0 ? _stirling_log_poisson_pdf_ad(αT, convert(T, zp)) :
                  ((αT - one(T)) * convert(T, log(zp)) - convert(T, zp) - SpecialFunctions.loggamma(αT))
            lc1 = _gamma_logq_ad(αT, convert(T, zp))
            lh1 = lp1 - lc1
            lh1p = _primal_f64(lh1)
            lhp = lh1p - log(θp)
            exp(lhp) == 0.0 && return zero(T)
            v0 = lhp > 709.782712893384 ? Inf : exp(lhp)
            h1p = exp(lh1p)
            aH = αp == 1.0 ? 0.0 : ((αp - 1.0) - zp + zp * h1p)
            aθ = -(1.0 + aH)
            res = _combine_ratio_partials_2(v0, HT, aH, Hp, θT, aθ, θp, lhp)
            if !(αT isa AbstractFloat)
                res += lhp > 709.782712893384 ? _scale_partials_safe(0.0, lh1, Inf) :
                       (convert(T, exp(lhp)) * (lh1 - convert(T, lh1p)))
            end
            return res
        end
        lp = αp > 100.0 ? (_stirling_log_poisson_pdf_ad(αT, z) - log_θ) :
             ((αT - one(T)) * _safe_log_ad(z) - z - log_θ - SpecialFunctions.loggamma(αT))
        lc = (α isa Union{AbstractFloat, Integer} && θ isa Union{AbstractFloat, Integer} && Hf isa AbstractFloat) ?
             convert(T, _safe_logccdf(d, Hp)) :
             _gamma_logq_ad(αT, z)
        lh = lp - lc
        lhp = _primal_f64(lh)
        exp(lhp) == 0.0 && return zero(T)
        lhp > 709.782712893384 && return _scale_partials_safe(Inf, lh, Inf)
        return convert(T, exp(lh))
    elseif d isa LogNormal
        Hp == 0.0 && return zero(T)
        isinf(Hp) && return zero(T)
        σ_ln = convert(T, d.σ)
        σp = _primal_f64(σ_ln)
        σp == 0.0 && return zero(T)
        μ_ln = convert(T, d.μ)
        HT = convert(T, Hf)
        lh_x = _safe_log_ad(HT)
        z_ln = _safe_div_ad(lh_x - μ_ln, σ_ln)
        zp_ln = _primal_f64(z_ln)
        if zp_ln < -1e153
            return zero(T)
        elseif zp_ln > 1e9 || (isinf(zp_ln) && zp_ln > 0.0)
            # Asymptotic Mills ratio h(H) ~ (log(H) - μ) / (H * σ^2), avoiding (-Inf) - (-Inf) = NaN
            y_ln = lh_x - μ_ln
            yp_ln = _primal_f64(y_ln)
            if (_dual_has_inf(lh_x) || _dual_has_inf(z_ln)) && !_is_nested_dual(HT) && !_is_nested_dual(μ_ln) && !_is_nested_dual(σ_ln)
                lhp = log(yp_ln) - log(Hp) - 2.0 * log(σp)
                exp(lhp) == 0.0 && return zero(T)
                v0 = lhp > 709.782712893384 ? Inf : exp(lhp)
                d_over_σ_fe = _fe_div((0.5, 1), _fe_from_f64(yp_ln))
                return _lognormal_hazard_partials(v0, lhp, HT, Hp, μ_ln, σ_ln, σp, zp_ln, d_over_σ_fe, 1.0)
            end
            lh = _safe_log_ad(y_ln) - lh_x - convert(T, 2.0) * _safe_log_ad(σ_ln)
            lhp = _primal_f64(lh)
            exp(lhp) == 0.0 && return zero(T)
            lhp > 709.782712893384 && return _scale_partials_safe(Inf, lh, Inf)
            return convert(T, exp(lh))
        end
        if (_dual_has_inf(lh_x) || _dual_has_inf(z_ln)) && !_is_nested_dual(HT) && !_is_nested_dual(μ_ln) && !_is_nested_dual(σ_ln)
            log_m_p, _, d_p, _, _ = _normal_mills_f64(zp_ln)
            lhp = log_m_p - log(Hp) - log(σp)
            exp(lhp) == 0.0 && return zero(T)
            v0 = lhp > 709.782712893384 ? Inf : exp(lhp)
            d_over_σ_fe = _fe_div(_fe_from_f64(d_p), _fe_from_f64(σp))
            return _lognormal_hazard_partials(v0, lhp, HT, Hp, μ_ln, σ_ln, σp, zp_ln, d_over_σ_fe, zp_ln * d_p)
        end
        log_m, _, _, _ = _normal_mills_ad(z_ln)
        lh = log_m - lh_x - _safe_log_ad(σ_ln)
        lhp = _primal_f64(lh)
        exp(lhp) == 0.0 && return zero(T)
        lhp > 709.782712893384 && return _scale_partials_safe(Inf, lh, Inf)
        return convert(T, exp(lh))
    end
    if Hf isa AbstractFloat && _dist_partype(d) <: AbstractFloat
        # Log-domain hazard pdf / ccdf avoids underflow in deep survival tails (e.g. H = 800)
        lp = Float64(Distributions.logpdf(d, Hp))
        lc = _safe_logccdf(d, Hp)
        if isfinite(lp) && isfinite(lc)
            return convert(T, exp(lp - lc))
        end
    end
    L = survival_laplace(m, Hf)
    return _primal_f64(L) > 0.0 ? convert(T, -survival_laplace_deriv(m, Hf) / L) : zero(T)
end
function effective_hazard(m::LeakyVaccine, H::Real)
    Hf = float(H)
    c = m.coverage
    ε = m.efficacy
    av = one(ε) - ε
    T = promote_type(typeof(Hf), typeof(c), typeof(ε))
    if c isa AbstractFloat && c <= 0.0
        return one(T)
    elseif c isa AbstractFloat && c >= 1.0
        return convert(T, av)
    end
    if _primal_f64(Hf) >= 0.0
        e_rel = (_primal_f64(ε) == 0.0 && isinf(_primal_f64(Hf))) ? one(T) : convert(T, exp(-ε * Hf))
        w1 = (one(c) - c) * e_rel
        w2 = convert(T, c)
    else
        e_inv = convert(T, exp(ε * Hf))
        w1 = convert(T, one(c) - c)
        w2 = c * e_inv
    end
    den = w1 + w2
    _primal_f64(den) == 0.0 && return one(T)
    return (w1 + w2 * av) / den
end
function effective_hazard(m::AllOrNothingVaccine, H::Real)
    Hf = float(H)
    p0 = m.coverage * m.efficacy
    T = promote_type(typeof(Hf), typeof(p0))
    if p0 isa AbstractFloat && p0 <= 0.0
        return one(T)
    elseif p0 isa AbstractFloat && p0 >= 1.0
        return zero(T)
    end
    if _primal_f64(Hf) >= 0.0
        w1 = (one(p0) - p0) * exp(-Hf)
        w2 = convert(T, p0)
    else
        w1 = convert(T, one(p0) - p0)
        w2 = p0 * exp(Hf)
    end
    den = w1 + w2
    _primal_f64(den) == 0.0 && return one(T)
    return w1 / den
end
function effective_hazard(m::DegreePGF, H::Real)
    Hf = float(H)
    d = m.dist
    if d isa Poisson
        return Distributions.rate(d) * exp(-Hf)
    elseif d isa Binomial
        n, p = Distributions.params(d)
        T = promote_type(typeof(Hf), typeof(float(p)))
        (p isa AbstractFloat && p == 0.0) && return zero(T)
        (p isa AbstractFloat && p == 1.0) && return convert(T, n)
        pp = _primal_f64(p)
        if pp <= 0.0 || pp >= 1.0
            x = exp(-Hf)
            if (isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0) || iszero(_primal_f64(x))
                return pp >= 1.0 ? convert(T, n) : zero(T)
            end
            w1 = convert(T, p) * x
            w0 = one(T) - convert(T, p)
            return convert(T, n) * (w1 / (w1 + w0))
        end
        lw1 = convert(T, log(p) - Hf)
        lw0 = convert(T, log1p(-p))
        m_max = _primal_f64(lw1) >= _primal_f64(lw0) ? lw1 : lw0
        w1 = exp(lw1 - m_max)
        w0 = exp(lw0 - m_max)
        return convert(T, n) * (w1 / (w1 + w0))
    elseif d isa Geometric
        p = Distributions.succprob(d)
        q = one(p) - p
        denom = p + q * (-expm1(-Hf))
        return (q * exp(-Hf)) / denom
    elseif d isa NegativeBinomial
        r, p = Distributions.params(d)
        q = one(p) - p
        denom = p + q * (-expm1(-Hf))
        return (r * q * exp(-Hf)) / denom
    else # DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        T = promote_type(typeof(Hf), float(eltype(xs)), float(eltype(ps)))
        xmin_p = Inf
        for i in eachindex(xs)
            if _primal_f64(ps[i]) > 0.0
                xp = _primal_f64(xs[i])
                xp < xmin_p && (xmin_p = xp)
            end
        end
        isfinite(xmin_p) || return zero(T)
        if isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0
            return convert(T, xmin_p)
        end
        log_w_max = -Inf
        for i in eachindex(xs)
            pi_p = _primal_f64(ps[i])
            if pi_p > 0.0
                lw_p = log(pi_p) - (_primal_f64(xs[i]) - xmin_p) * _primal_f64(Hf)
                lw_p > log_w_max && (log_w_max = lw_p)
            end
        end
        isfinite(log_w_max) || return zero(T)
        num = zero(T); den = zero(T)
        for i in eachindex(xs)
            psi = ps[i]
            pi_p = _primal_f64(psi)
            (psi isa Union{AbstractFloat, Integer} && pi_p <= 0.0) && continue
            dx_i = convert(T, xs[i]) - convert(T, xmin_p)
            e_i = -dx_i * Hf
            wi = if pi_p > 0.0
                exp(log(convert(T, psi)) + e_i - convert(T, log_w_max))
            else
                e_sh = e_i - convert(T, log_w_max)
                ep = _primal_f64(e_sh)
                ep <= 709.0 ? (convert(T, psi) * exp(e_sh)) :
                    ((convert(T, psi) * exp(convert(T, 709.0))) * exp(min(ep - 709.0, 709.0)))
            end
            den += wi
            num += convert(T, xs[i]) * wi
        end
        return num / den
    end
end

function effective_hazard(m::BivariateTraitLaplace, H::Real)
    Hf = float(H)
    if m.kind === :discrete
        amin = Inf
        for i in eachindex(m.probs)
            m.probs[i] > 0.0 && (amin = min(amin, m.sus_vals[i]))
        end
        isfinite(amin) || return zero(Hf)
        if isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0
            return convert(typeof(Hf), amin)
        end
        lws = [m.probs[i] > 0.0 ? ((m.sus_vals[i] == amin) ? convert(typeof(Hf), log(m.probs[i])) : (log(m.probs[i]) - (m.sus_vals[i] - amin) * Hf)) : convert(typeof(Hf), -Inf) for i in eachindex(m.probs)]
        m_max = lws[argmax(_primal_f64.(lws))]
        isfinite(_primal_f64(m_max)) || return zero(Hf)
        # R25-M52: Normalize weights before multiplying by sus_vals so large equal sus_vals never overflow num
        ws = Vector{typeof(Hf)}(undef, length(m.probs))
        den = zero(Hf)
        for i in eachindex(m.probs)
            if isfinite(_primal_f64(lws[i]))
                wi = exp(lws[i] - m_max)
                ws[i] = wi
                den += wi
            else
                ws[i] = zero(Hf)
            end
        end
        num = zero(Hf)
        for i in eachindex(m.probs)
            isfinite(_primal_f64(lws[i])) || continue
            num += m.sus_vals[i] * (ws[i] / den)
        end
        return num
    end
    return m.sus_shape / (m.sus_shape + Hf)
end

"""
    remaining_susceptibility_var(m::AbstractSusceptibilityMap, H::Real)

Return `-h_eff'(H)`. By the cumulant-generating property of Laplace transforms,
`-h_eff'(H) = Var(A | T > t) >= 0` for every frailty (completely monotone) map.
A **negative** value certifies a violation of Bernstein complete monotonicity
(increasing hazard / multi-hit cooperative infection).
"""
function remaining_susceptibility_var(m::AbstractSusceptibilityMap, H::Real)
    L = survival_laplace(m, H)
    _primal_f64(L) > 0 || return zero(float(H))
    L1_over_L = survival_laplace_deriv(m, H) / L
    L2_over_L = _survival_laplace_d2(m, H) / L
    return L2_over_L - L1_over_L * L1_over_L
end
function remaining_susceptibility_var(m::BivariateTraitLaplace, H::Real)
    Hf = float(H)
    if m.kind === :discrete
        amin = Inf
        for i in eachindex(m.probs)
            m.probs[i] > 0.0 && (amin = min(amin, m.sus_vals[i]))
        end
        isfinite(amin) || return zero(Hf)
        if isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0
            return zero(Hf)
        end
        lws = [m.probs[i] > 0.0 ? ((m.sus_vals[i] == amin) ? convert(typeof(Hf), log(m.probs[i])) : (log(m.probs[i]) - (m.sus_vals[i] - amin) * Hf)) : convert(typeof(Hf), -Inf) for i in eachindex(m.probs)]
        m_max = lws[argmax(_primal_f64.(lws))]
        isfinite(_primal_f64(m_max)) || return zero(Hf)
        den = zero(Hf)
        ws = Vector{typeof(Hf)}(undef, length(m.probs))
        for i in eachindex(m.probs)
            if isfinite(_primal_f64(lws[i]))
                wi = exp(lws[i] - m_max)
                ws[i] = wi
                den += wi
            else
                ws[i] = zero(Hf)
            end
        end
        μ_a = zero(Hf)
        for i in eachindex(m.probs)
            isfinite(_primal_f64(lws[i])) || continue
            μ_a += m.sus_vals[i] * (ws[i] / den)
        end
        v_num = zero(Hf)
        for i in eachindex(m.probs)
            isfinite(_primal_f64(lws[i])) || continue
            da = m.sus_vals[i] - μ_a
            v_num += (ws[i] / den) * da * da
        end
        return v_num
    end
    inv_d = inv(m.sus_shape + Hf)
    return (m.sus_shape * inv_d) * inv_d
end
remaining_susceptibility_var(::HomogeneousSusceptibility, H::Real) = zero(float(H))
function remaining_susceptibility_var(m::GammaFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.mean_a), typeof(m.k))
    (isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0) && return zero(T)
    h_eff = _gamma_eff_hazard(m.mean_a, m.k, Hf)
    return convert(T, h_eff * (h_eff / m.k))
end
function remaining_susceptibility_var(m::InverseGaussianFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.mean_a), typeof(m.σ2))
    if Hf == zero(Hf) && Hf isa AbstractFloat
        return convert(T, m.σ2)
    elseif isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0
        return zero(T)
    elseif _primal_f64(Hf) > 0.0
        log_r = _ig_log_r(m, Hf)
        return convert(T, exp(log(m.σ2) - 3.0 * log_r))
    end
    return convert(T, m.σ2 / (one(T) + 2 * (m.σ2 / m.mean_a) * Hf)^(1.5))
end
function remaining_susceptibility_var(m::TweedieFrailty, H::Real)
    Hf = float(H)
    T = promote_type(typeof(Hf), typeof(m.p_immune), typeof(m.k), typeof(m.mean_active))
    if isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0
        return zero(T)
    end
    h_act = convert(T, _gamma_eff_hazard(m.mean_active, m.k, Hf))
    v_act = convert(T, h_act * (h_act / convert(T, m.k)))
    if m.p_immune isa AbstractFloat && m.p_immune <= 0.0
        return v_act
    end
    q_act = _tweedie_active_prob(m, Hf)
    return q_act * v_act + q_act * (one(q_act) - q_act) * h_act * h_act
end
function remaining_susceptibility_var(m::LeakyVaccine, H::Real)
    Hf = float(H)
    c = m.coverage
    ε = m.efficacy
    T = promote_type(typeof(Hf), typeof(c), typeof(ε))
    if c isa AbstractFloat && (c <= 0.0 || c >= 1.0)
        return zero(T)
    end
    if _primal_f64(Hf) >= 0.0
        e_rel = (_primal_f64(ε) == 0.0 && isinf(_primal_f64(Hf))) ? one(T) : convert(T, exp(-ε * Hf))
        w1 = (one(c) - c) * e_rel
        w2 = convert(T, c)
    else
        e_inv = convert(T, exp(ε * Hf))
        w1 = convert(T, one(c) - c)
        w2 = c * e_inv
    end
    den = w1 + w2
    _primal_f64(den) == 0.0 && return zero(T)
    return (w1 / den) * (w2 / den) * ε^2
end
function remaining_susceptibility_var(m::AllOrNothingVaccine, H::Real)
    Hf = float(H)
    p0 = m.coverage * m.efficacy
    T = promote_type(typeof(Hf), typeof(p0))
    if p0 isa AbstractFloat && (p0 <= 0.0 || p0 >= 1.0)
        return zero(T)
    end
    if _primal_f64(Hf) >= 0.0
        w1 = (one(p0) - p0) * exp(-Hf)
        w2 = convert(T, p0)
    else
        w1 = convert(T, one(p0) - p0)
        w2 = p0 * exp(Hf)
    end
    den = w1 + w2
    _primal_f64(den) == 0.0 && return zero(T)
    return (w1 / den) * (w2 / den)
end
function remaining_susceptibility_var(m::DegreePGF, H::Real)
    Hf = float(H)
    d = m.dist
    if d isa Poisson
        return Distributions.rate(d) * exp(-Hf)
    elseif d isa Binomial
        n, p = Distributions.params(d)
        T = promote_type(typeof(Hf), typeof(float(p)))
        (p isa AbstractFloat && (p == 0.0 || p == 1.0)) && return zero(T)
        pp = _primal_f64(p)
        if pp <= 0.0 || pp >= 1.0
            x = exp(-Hf)
            if (isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0) || iszero(_primal_f64(x))
                return zero(T)
            end
            w1 = convert(T, p) * x
            w0 = one(T) - convert(T, p)
            pt = w1 / (w1 + w0)
            return convert(T, n) * pt * (one(T) - pt)
        end
        lw1 = convert(T, log(p) - Hf)
        lw0 = convert(T, log1p(-p))
        m_max = _primal_f64(lw1) >= _primal_f64(lw0) ? lw1 : lw0
        w1 = exp(lw1 - m_max)
        w0 = exp(lw0 - m_max)
        pt = w1 / (w1 + w0)
        return convert(T, n) * pt * (one(T) - pt)
    elseif d isa Geometric
        p = Distributions.succprob(d)
        q = one(p) - p
        denom = p + q * (-expm1(-Hf))
        return (q / denom) * (exp(-Hf) / denom)
    elseif d isa NegativeBinomial
        r, p = Distributions.params(d)
        q = one(p) - p
        denom = p + q * (-expm1(-Hf))
        return (r * q / denom) * (exp(-Hf) / denom)
    else # DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        T = promote_type(typeof(Hf), float(eltype(xs)), float(eltype(ps)))
        xmin_p = Inf
        for i in eachindex(xs)
            if _primal_f64(ps[i]) > 0.0
                xp = _primal_f64(xs[i])
                xp < xmin_p && (xmin_p = xp)
            end
        end
        isfinite(xmin_p) || return zero(T)
        if isinf(_primal_f64(Hf)) && _primal_f64(Hf) > 0.0
            return zero(T)
        end
        log_w_max = -Inf
        for i in eachindex(xs)
            pi_p = _primal_f64(ps[i])
            if pi_p > 0.0
                lw_p = log(pi_p) - (_primal_f64(xs[i]) - xmin_p) * _primal_f64(Hf)
                lw_p > log_w_max && (log_w_max = lw_p)
            end
        end
        isfinite(log_w_max) || return zero(T)
        m1 = zero(T); den = zero(T)
        ws = Vector{T}(undef, length(xs))
        for i in eachindex(xs)
            psi = ps[i]
            pi_p = _primal_f64(psi)
            if psi isa Union{AbstractFloat, Integer} && pi_p <= 0.0
                ws[i] = zero(T)
                continue
            end
            dx_i = convert(T, xs[i]) - convert(T, xmin_p)
            e_i = -dx_i * Hf
            wi = if pi_p > 0.0
                exp(log(convert(T, psi)) + e_i - convert(T, log_w_max))
            else
                e_sh = e_i - convert(T, log_w_max)
                ep = _primal_f64(e_sh)
                ep <= 709.0 ? (convert(T, psi) * exp(e_sh)) :
                    ((convert(T, psi) * exp(convert(T, 709.0))) * exp(min(ep - 709.0, 709.0)))
            end
            ws[i] = wi
            den += wi
            m1 += convert(T, xs[i]) * wi
        end
        μ_t = m1 / den
        v_acc = zero(T)
        for i in eachindex(xs)
            wi = ws[i]
            (wi isa AbstractFloat && wi == 0.0) && continue
            dx = convert(T, xs[i]) - μ_t
            v_acc += wi * dx * dx
        end
        return v_acc / den
    end
end
function remaining_susceptibility_var(m::MultiHitThreshold, H::Real)
    d = m.dist
    Hf = float(H)
    Hp = _primal_f64(Hf)
    T = promote_type(typeof(Hf), _dist_partype(d))
    Hp < 0.0 && return zero(T)
    if d isa Exponential
        return zero(T)
    elseif d isa Weibull
        α, θ = Distributions.shape(d), Distributions.scale(d)
        αp = _primal_f64(α)
        αT = convert(T, α)
        θT = convert(T, θ)
        HT = convert(T, Hf)
        if Hp <= 0.0
            (αp == 1.0 && α isa Union{AbstractFloat, Integer}) && return zero(T)
            if αp == 2.0
                lm2 = log(convert(T, 2.0)) - convert(T, 2.0) * _safe_log_ad(θT)
                return _primal_f64(lm2) > 709.782712893384 ? (convert(T, -Inf) + _scale_partials_safe(0.0, θT, Inf)) : convert(T, -exp(lm2))
            elseif αp == 3.0
                return Hf isa AbstractFloat ? zero(T) :
                       (isfinite(6.0 * inv(_primal_f64(θ))^3) ? convert(T, -convert(T, 6.0) * _safe_div_ad(_safe_div_ad(_safe_div_ad(HT, θT), θT), θT)) :
                        _scale_partials_safe(0.0, HT, -Inf))
            end
            αp > 2.0 && return zero(T)
            return convert(T, αp > 1.0 ? -Inf : (αp < 1.0 ? Inf : zero(T)))
        elseif isinf(Hp) && Hp > 0.0
            (αp == 1.0 && α isa Union{AbstractFloat, Integer}) && return zero(T)
            if αp == 2.0
                lm2 = log(convert(T, 2.0)) - convert(T, 2.0) * _safe_log_ad(θT)
                return _primal_f64(lm2) > 709.782712893384 ? (convert(T, -Inf) + _scale_partials_safe(0.0, θT, Inf)) : convert(T, -exp(lm2))
            end
            return αp > 2.0 ? convert(T, -Inf) : zero(T)
        end
        (α isa Union{AbstractFloat, Integer} && αp == 1.0) && return zero(T)
        θp = _primal_f64(θ)
        if αp == 1.0 && !_is_nested_dual(αT) && !_is_nested_dual(θT) && !_is_nested_dual(HT)
            l0_1 = -log(θp) - log(Hp)
            return _scale_partials_safe(0.0, αT, l0_1 > 709.782712893384 ? -Inf : -exp(l0_1))
        end
        # h(H) = (α / θ) * (H / θ)^(α - 1) => -h'(H) = -(α (α - 1) / θ^2) * (H / θ)^(α - 2)
        # Compute magnitude in log space with (α - 1) factored out to prevent overflow/underflow and preserve Dual at α = 1.
        log_θ = _safe_log_ad(θT)
        log_H = _safe_log_ad(HT)
        if (_dual_has_inf(log_θ) || _dual_has_inf(log_H)) && !_is_nested_dual(αT) && !_is_nested_dual(θT) && !_is_nested_dual(HT)
            lrp = log(Hp) - log(θp)
            l0 = log(αp) - 2.0 * log(θp) + (αp - 2.0) * lrp
            if αp == 1.0
                return !(αT isa AbstractFloat) ? _scale_partials_log_safe(0.0, -αT, l0) : zero(T)
            end
            s_v = αp > 1.0 ? -1.0 : 1.0
            log_abs_v = l0 + log(abs(αp - 1.0))
            v0 = log_abs_v > 709.782712893384 ? (s_v * Inf) : (s_v * exp(log_abs_v))
            fac_α = -(1.0 + (αp - 1.0) * (1.0 / αp + lrp))
            res = _combine_ratio_partials_2(v0, HT, s_v * (αp - 2.0), Hp, θT, -s_v * αp, θp, log_abs_v)
            if !(αT isa AbstractFloat) && fac_α != 0.0
                res += _scale_partials_log_safe(0.0, fac_α > 0.0 ? αT : -αT, l0 + log(abs(fac_α)))
            end
            return res
        end
        log_mag = _safe_log_ad(αT) - convert(T, 2.0) * log_θ + (αT - convert(T, 2.0)) * _log_ratio_near(HT, θT)
        l0 = _primal_f64(log_mag)
        if l0 > 709.782712893384
            αp == 1.0 && return _scale_partials_safe(0.0, αT, -Inf)
            return convert(T, αp > 1.0 ? -Inf : Inf)
        elseif αp == 1.0 && l0 > 350.0
            s_half = exp(0.5 * l0)
            return convert(T, ((-(αT - one(T)) * s_half) * exp(log_mag - convert(T, l0))) * s_half)
        end
        return convert(T, -(αT - one(T)) * exp(log_mag))
    elseif d isa Gamma || d isa Erlang
        # R24-M31 / R25-M17 / R26-M10 / R26-M12 / R27-H6 / R27-M9: Exact cancellation-free -h'(H) for Gamma/Erlang
        # Using R(z) = Γ(α, z) / (z^(α-1) e^(-z)) so h(H) = 1/(θ R(z)) and -h'(H) = (z^2 R'(z)) / (H^2 R(z)^2).
        α, θ = Distributions.shape(d), Distributions.scale(d)
        αp = _primal_f64(α)
        θp = _primal_f64(θ)
        αT = convert(T, α)
        θT = convert(T, θ)
        HT = convert(T, Hf)
        if Hp <= 0.0
            αp == 1.0 && return zero(T)
            if αp == 2.0
                lm2 = -convert(T, 2.0) * _safe_log_ad(θT)
                if _primal_f64(lm2) > 709.782712893384
                    return Hf isa AbstractFloat ? (convert(T, -Inf) + _scale_partials_safe(0.0, θT, Inf)) :
                           (convert(T, -Inf) + _scale_partials_safe(0.0, θT, Inf) + _scale_partials_safe(0.0, HT, Inf))
                end
                return Hf isa AbstractFloat ? convert(T, -exp(lm2)) :
                       convert(T, -exp(lm2) + convert(T, 2.0) * _safe_div_ad(_safe_div_ad(_safe_div_ad(HT, θT), θT), θT))
            elseif αp == 3.0
                return Hf isa AbstractFloat ? zero(T) :
                       (isfinite(inv(θp)^3) ? convert(T, -_safe_div_ad(_safe_div_ad(_safe_div_ad(HT, θT), θT), θT) * (one(T) - convert(T, 2.0) * _safe_div_ad(HT, θT))) :
                        _scale_partials_safe(0.0, HT, -Inf))
            end
            αp > 2.0 && return zero(T)
            return convert(T, αp > 1.0 ? -Inf : Inf)
        elseif isinf(Hp) && Hp > 0.0
            return zero(T)
        end
        (α isa Union{AbstractFloat, Integer} && αp == 1.0) && return zero(T)
        z = _safe_div_ad(HT, θT)
        zp = _primal_f64(z)
        isinf(zp) && return zero(T)
        if isinteger(αp) && 2.0 <= αp <= 25.0 && α isa Union{AbstractFloat, Integer}
            k_int = Int(αp)
            log_H = _safe_log_ad(HT)
            log_θ = _safe_log_ad(θT)
            if zp <= 1.0
                if (_dual_has_inf(z) || _dual_has_inf(log_θ) || _dual_has_inf(log_H)) &&
                   !_is_nested_dual(HT) && !_is_nested_dual(θT)
                    cj = 1.0
                    for m_i in 2:(k_int - 1); cj *= Float64(m_i); end
                    P0 = cj; dP0 = 0.0; Q0 = Float64(k_int - 1) * cj; dQ0 = 0.0
                    for j in 1:(k_int - 1)
                        dP0 += cj
                        j <= k_int - 2 && (dQ0 += Float64(k_int - 1 - j) * cj)
                        cj = cj * zp / Float64(j)
                        P0 += cj
                        j <= k_int - 2 && (Q0 += Float64(k_int - 1 - j) * cj)
                    end
                    log_mag0 = (k_int == 2 ? 0.0 : Float64(k_int - 2) * (log(Hp) - log(θp))) +
                               log(Q0) - 2.0 * (log(θp) + log(P0))
                    exp(log_mag0) == 0.0 && return zero(T)
                    v0 = log_mag0 > 709.782712893384 ? -Inf : -exp(log_mag0)
                    dlogm_z = Float64(k_int - 2) + zp * (dQ0 / Q0 - 2.0 * dP0 / P0)
                    return _combine_ratio_partials_2(v0, HT, -dlogm_z, Hp, θT, 2.0 + dlogm_z, θp, log_mag0)
                end
                # R26-M12: Multiply through by z^(k-1): P(z) = ∑_{j=0}^{k-1} ((k-1)!/j!) z^j,
                # Q(z) = ∑_{j=0}^{k-2} (k-1-j)((k-1)!/j!) z^j => -h'(H) = -(z^(k-2) * Q(z)) / (θ^2 * P(z)^2)
                c_j = one(T)
                for m_i in 2:(k_int - 1)
                    c_j *= convert(T, m_i)
                end
                P_val = c_j
                Q_val = convert(T, k_int - 1) * c_j
                for j in 1:(k_int - 1)
                    c_j = c_j * z / convert(T, j)
                    P_val += c_j
                    if j <= k_int - 2
                        Q_val += convert(T, k_int - 1 - j) * c_j
                    end
                end
                log_z_eff = zp > 0.0 ? _safe_log_ad(z) : (log_H - log_θ)
                log_mag = (k_int == 2 ? zero(T) : (convert(T, k_int - 2) * log_z_eff)) +
                          log(Q_val) - convert(T, 2.0) * (log_θ + log(P_val))
                lmp = _primal_f64(log_mag)
                exp(lmp) == 0.0 && return zero(T)
                lmp > 709.782712893384 && return _scale_partials_safe(-Inf, log_mag, -Inf)
                return convert(T, -exp(log_mag))
            end
            inv_z = _safe_div_ad(θT, HT)
            if (_dual_has_inf(inv_z) || _dual_has_inf(log_θ) || _dual_has_inf(log_H)) &&
               !_is_nested_dual(HT) && !_is_nested_dual(θT)
                w0 = θp / Hp
                R0 = 1.0; dR0 = 0.0; Ql0 = 0.0; dQl0 = 0.0; t0 = 1.0
                for m_i in 1:(k_int - 1)
                    t_s = t0 * Float64(k_int - m_i)
                    dR0 += Float64(m_i) * t_s
                    m_i >= 2 && (dQl0 += Float64(m_i * (m_i - 1)) * t_s / w0)
                    t0 = t_s * w0
                    R0 += t0
                    Ql0 += Float64(m_i) * t_s
                end
                log_mag0 = log(Ql0) - 2.0 * (log(Hp) + log(R0))
                exp(log_mag0) == 0.0 && return zero(T)
                v0 = log_mag0 > 709.782712893384 ? -Inf : -exp(log_mag0)
                dlogm_w = w0 * (dQl0 / Ql0 - 2.0 * dR0 / R0)
                return _combine_ratio_partials_2(v0, HT, 2.0 + dlogm_w, Hp, θT, -dlogm_w, θp, log_mag0)
            end
            # R27-M9: Factor z^2 * θ^2 = H^2 so tiny θ^2 never underflows to 0/0 = NaN:
            # R(z) = ∑_{m=0}^{k-1} c_m z^{-m}, Q_large(z) = -z^2 R'(z) = ∑_{m=1}^{k-1} m c_m z^{-(m-1)}
            R_val = one(T)
            Q_large = zero(T)
            term = one(T)
            for m_i in 1:(k_int - 1)
                term_s = term * convert(T, k_int - m_i)
                term = term_s * inv_z
                R_val += term
                Q_large += convert(T, m_i) * term_s
            end
            log_mag = log(Q_large) - convert(T, 2.0) * (log_H + log(R_val))
            lmp = _primal_f64(log_mag)
            exp(lmp) == 0.0 && return zero(T)
            lmp > 709.782712893384 && return _scale_partials_safe(-Inf, log_mag, -Inf)
            return convert(T, -exp(log_mag))
        elseif zp == 0.0 || (zp < 1e-100 && αp * (log(Hp) - log(θp)) < -40.0)
            if αp == 1.0 && !_is_nested_dual(αT) && !_is_nested_dual(θT) && !_is_nested_dual(HT)
                l0_1 = -log(θp) - log(Hp)
                return _scale_partials_safe(0.0, αT, l0_1 > 709.782712893384 ? -Inf : -exp(l0_1))
            end
            # Tiny/underflowed z = H / θ with Q(α, z) == 1 to machine precision: combine log_H directly
            # so (α - 2) * log_H never cancels (+Inf) + (-Inf) = NaN!
            log_H = _safe_log_ad(HT)
            log_θ = _safe_log_ad(θT)
            if (_dual_has_inf(log_H) || _dual_has_inf(log_θ)) &&
               !_is_nested_dual(αT) && !_is_nested_dual(θT) && !_is_nested_dual(HT)
                lrp = log(Hp) - log(θp)
                lp_P = αp * lrp - SpecialFunctions.loggamma(αp + 1.0)
                log_Q = lp_P < -745.1332191019412 ? 0.0 : (lp_P > -0.6931471805599453 ? log(-expm1(lp_P)) : log1p(-exp(lp_P)))
                l0 = (αp - 2.0) * log(Hp) - αp * log(θp) - SpecialFunctions.loggamma(αp) - zp - log_Q
                log_hH0 = αp * lrp - SpecialFunctions.loggamma(αp) - zp - log_Q
                hH0 = log_hH0 < -740.0 ? 0.0 : exp(log_hH0)
                fac0 = (1.0 - αp) - hH0 + zp
                if fac0 == 0.0
                    return zero(T)
                end
                l_tot = l0 + log(abs(fac0))
                exp(l_tot) == 0.0 && return zero(T)
                s_f = sign(fac0)
                v0 = l_tot > 709.782712893384 ? (s_f * Inf) : (s_f * exp(l_tot))
                c1 = (αp - 2.0 + hH0) * fac0 - hH0 * (αp + hH0)
                c2 = 1.0 - fac0 + hH0
                if c1 == 0.0 || (c2 != 0.0 && log(abs(c2)) - log(θp) > log(abs(c1)) - log(Hp) + 40.0)
                    aH_eff = c2
                    Hp_use = θp
                elseif c2 == 0.0 || (log(abs(c1)) - log(Hp) > log(abs(c2)) - log(θp) + 40.0)
                    aH_eff = c1
                    Hp_use = Hp
                else
                    r_c = exp((log(abs(c2)) - log(θp)) - (log(abs(c1)) - log(Hp)))
                    aH_eff = c1 + copysign(abs(c1) * r_c, c2)
                    Hp_use = Hp
                end
                aθ_eff = (αp + hH0) * (hH0 - fac0) - zp * c2
                res = _combine_ratio_partials_2(v0, HT, aH_eff, Hp_use, θT, aθ_eff, θp, l0)
                if !(αT isa AbstractFloat)
                    pq_ratio = (lp_P < -745.1332191019412 || !isfinite(log_Q)) ? 0.0 : exp(lp_P - log_Q)
                    dl0_dα = (lrp - SpecialFunctions.digamma(αp)) + pq_ratio * (lrp - SpecialFunctions.digamma(αp + 1.0))
                    dα_l = dl0_dα * (fac0 - hH0) - 1.0
                    if dα_l != 0.0
                        res += _scale_partials_log_safe(0.0, dα_l > 0.0 ? αT : -αT, l0 + log(abs(dα_l)))
                    end
                end
                return res
            end
            log_P = αT * (log_H - log_θ) - SpecialFunctions.loggamma(αT + one(T))
            log_Q = _log1mexp_ad(log_P)
            log_h_over_H = (αT - convert(T, 2.0)) * log_H - αT * log_θ - SpecialFunctions.loggamma(αT) - z - log_Q
            if _primal_f64(log_h_over_H) > 709.782712893384
                αp == 1.0 && return _scale_partials_safe(0.0, αT, -Inf)
                return convert(T, αp < 1.0 ? Inf : -Inf)
            end
            log_hH = αT * (log_H - log_θ) - SpecialFunctions.loggamma(αT) - z - log_Q
            hH_term = _primal_f64(log_hH) < -740.0 ? zero(T) : exp(log_hH)
            return convert(T, exp(log_h_over_H) * ((one(T) - αT) - hH_term + z))
        elseif zp > max(50.0, 15.0 * abs(αp))
            inv_z = _safe_div_ad(θT, HT)
            R_val = one(T)
            S_large = zero(T)
            term = one(T)
            for m_i in 1:18
                term_s = term * (αT - convert(T, m_i))
                nxt = term_s * inv_z
                if m_i > 1 && abs(_primal_f64(nxt)) > abs(_primal_f64(term))
                    break
                end
                term = nxt
                R_val += term
                s_term = convert(T, m_i) * term_s
                S_large -= s_term
                (_dual_abs_le(term, 1e-16 * abs(_primal_f64(R_val))) &&
                 _dual_abs_le(s_term, 1e-16 * max(abs(_primal_f64(S_large)), floatmin(Float64)))) && break
            end
            log_sc = -convert(T, 2.0) * (_safe_log_ad(HT) + log(R_val))
            lscp = _primal_f64(log_sc)
            sp_l = _primal_f64(S_large)
            if lscp > 709.782712893384 || (sp_l != 0.0 && log(abs(sp_l)) + lscp > 709.782712893384)
                αp == 1.0 && return _scale_partials_safe(0.0, αT, -Inf)
                sp_l == 0.0 && return _scale_partials_safe(0.0, S_large, Inf)
                return convert(T, sp_l > 0.0 ? Inf : -Inf)
            end
            return convert(T, S_large * exp(log_sc))
        end
        z_eval = (αp == 1.0 && !_is_nested_dual(z)) ? zp : z
        h1 = convert(T, effective_hazard(MultiHitThreshold(Gamma(α, one(α))), z_eval))
        v1 = -h1 * (h1 + (αT - one(T)) * _safe_inv_ad(convert(T, z_eval)) - one(T))
        if αp == 1.0 && !_is_nested_dual(z)
            # Exact v1(1, z) == 0 with ∂v1/∂z == 0; remove 1-ULP rounding noise in h1 - 1 before θ^-2 scaling
            v1 = v1 - convert(T, _primal_f64(v1))
        end
        v1p = _primal_f64(v1)
        if v1p == 0.0 && v1 isa AbstractFloat
            return zero(T)
        end
        log_scale = -convert(T, 2.0) * _safe_log_ad(θT)
        lsp = _primal_f64(log_scale)
        if lsp > 709.782712893384 || (v1p != 0.0 && log(abs(v1p)) + lsp > 709.782712893384)
            αp == 1.0 && return _scale_partials_safe(0.0, αT, -Inf)
            v1p == 0.0 && return _scale_partials_safe(0.0, v1, Inf)
            return convert(T, v1p > 0.0 ? Inf : -Inf)
        end
        if abs(lsp) > 700.0
            s_half = exp(-_safe_log_ad(θT))
            return convert(T, (v1 * s_half) * s_half)
        end
        return convert(T, v1 * exp(log_scale))
    elseif d isa LogNormal
        Hp <= 0.0 && return zero(T)
        isinf(Hp) && return zero(T)
        σ_ln = convert(T, d.σ)
        σp = _primal_f64(σ_ln)
        σp == 0.0 && return zero(T)
        μ_ln = convert(T, d.μ)
        HT = convert(T, Hf)
        lh_x = _safe_log_ad(HT)
        z_ln = _safe_div_ad(lh_x - μ_ln, σ_ln)
        zp_ln = _primal_f64(z_ln)
        if zp_ln < -1e153
            return zero(T)
        elseif zp_ln > 1e9 || (isinf(zp_ln) && zp_ln > 0.0)
            # Exact 2-term Mills-ratio asymptotic expansion:
            # -h'(H) = (y - 1) / (H^2 * σ^2) + (y + 1) / (H^2 * y^2) + O(σ^2 / (H^2 * y^4)), y = log(H) - μ
            y_ln = lh_x - μ_ln
            yp_ln = _primal_f64(y_ln)
            num_d = y_ln - one(T)
            np = _primal_f64(num_d)
            lsc1p = -2.0 * (log(Hp) + log(σp))
            lsc2p = log(yp_ln + 1.0) - 2.0 * (log(Hp) + log(yp_ln))
            if (_dual_has_inf(lh_x) || _dual_has_inf(z_ln) || lsc1p > 709.782712893384 || lsc2p > 709.782712893384) &&
               !_is_nested_dual(HT) && !_is_nested_dual(μ_ln) && !_is_nested_dual(σ_ln)
                sc1_fe = _fe_exp(lsc1p)
                sc2_fe = _fe_exp(lsc2p)
                t1_fe = np == 0.0 ? (0.0, 0) : _fe_mul(_fe_from_f64(np), sc1_fe)
                v0 = _fe_to_f64(_fe_add(t1_fe, sc2_fe), 0.0)
                if HT isa AbstractFloat && μ_ln isa AbstractFloat && σ_ln isa AbstractFloat
                    return convert(T, v0)
                end
                return _lognormal_rsv_asym_partials(v0, HT, Hp, μ_ln, σ_ln, σp, yp_ln, np, sc1_fe, sc2_fe)
            end
            # Term 1: (y - 1) / (H^2 * σ^2)
            t1 = if np == 0.0
                lsc1p > 709.782712893384 ? _scale_partials_safe(0.0, num_d, Inf) :
                (exp(lsc1p) == 0.0 ? zero(T) : convert(T, num_d * exp(-convert(T, 2.0) * (lh_x + _safe_log_ad(σ_ln)))))
            else
                s_n = np > 0.0 ? 1.0 : -1.0
                lsc1 = -convert(T, 2.0) * (lh_x + _safe_log_ad(σ_ln))
                log_abs = _safe_log_ad(np > 0.0 ? num_d : -num_d) + lsc1
                lap = _primal_f64(log_abs)
                exp(lap) == 0.0 ? zero(T) :
                (lap > 709.782712893384 ? _scale_partials_safe(s_n * Inf, log_abs, s_n * Inf) :
                 convert(T, convert(T, s_n) * exp(log_abs)))
            end
            # Term 2: (y + 1) / (H^2 * y^2) (required near y = 1 where Term 1 vanishes!)
            t2 = if exp(lsc2p) == 0.0 || (np != 0.0 && log(abs(np)) + lsc1p > lsc2p + 45.0)
                zero(T)
            else
                l2 = _safe_log_ad(y_ln + one(T)) - convert(T, 2.0) * (lh_x + _safe_log_ad(y_ln))
                l2p = _primal_f64(l2)
                l2p > 709.782712893384 ? _scale_partials_safe(Inf, l2, Inf) : convert(T, exp(l2))
            end
            isinf(_primal_f64(t1)) && return t1
            return convert(T, t1 + t2)
        end
        # Scale-invariant Mills ratio factorization: -h'(H) = (m(z) / (H^2 * σ)) * (1 - d(z) / σ)
        # where d(z) = m(z) - z > 0 strictly, eliminating (+Inf) - (+Inf) = NaN in Float64 & AD!
        if (_dual_has_inf(lh_x) || _dual_has_inf(z_ln)) && !_is_nested_dual(HT) && !_is_nested_dual(μ_ln) && !_is_nested_dual(σ_ln)
            log_m_p, _, d_p, cf_p, cf2_p = _normal_mills_f64(zp_ln)
            log_pref_p = log_m_p - 2.0 * log(Hp) - log(σp)
            d_over_σ_fe = _fe_div(_fe_from_f64(d_p), _fe_from_f64(σp))
            g0_fe = if zp_ln > 8.0
                yp_ln = log(Hp) - _primal_f64(μ_ln)
                scf_fe = _fe_mul(_fe_from_f64(σp), _fe_from_f64(cf_p))
                _fe_div(_fe_add(_fe_from_f64(yp_ln - 1.0), scf_fe), _fe_add(_fe_from_f64(yp_ln), scf_fe))
            else
                _fe_add((0.5, 1), _fe_neg(d_over_σ_fe))
            end
            v0 = _fe_to_f64(g0_fe, log_pref_p)
            num_cz = zp_ln > 8.0 ? (d_p * d_p * cf_p * (cf_p - cf2_p)) : (1.0 - zp_ln * d_p - 2.0 * d_p * d_p)
            cz_fe = _fe_add(_fe_from_f64(d_p), _fe_div(_fe_from_f64(num_cz), _fe_from_f64(σp)))
            cσ_fe = _fe_add(d_over_σ_fe, _fe_neg(g0_fe))
            return _lognormal_rsv_partials(v0, log_pref_p, HT, Hp, μ_ln, σ_ln, σp, zp_ln, g0_fe, cz_fe, cσ_fe)
        end
        log_m, _, d_val, cf_val = _normal_mills_ad(z_ln)
        log_pref = log_m - convert(T, 2.0) * lh_x - _safe_log_ad(σ_ln)
        lpp = _primal_f64(log_pref)
        f_val = if zp_ln > 8.0
            y_ln = lh_x - μ_ln
            scf = σ_ln * cf_val
            _safe_div_ad((y_ln - one(T)) + scf, y_ln + scf)
        else
            one(T) - _safe_div_ad(d_val, σ_ln)
        end
        fp = _primal_f64(f_val)
        if fp == 0.0
            exp(lpp) == 0.0 && return zero(T)
            return lpp > 709.782712893384 ? _scale_partials_safe(0.0, f_val, Inf) : convert(T, exp(log_pref) * f_val)
        elseif isinf(fp)
            # Only occurs when d_val / σ_ln overflows (+Inf); 1 - d/σ == -d/σ to >300 digits
            log_mag = log_pref + _safe_log_ad(d_val) - _safe_log_ad(σ_ln)
            lmp = _primal_f64(log_mag)
            exp(lmp) == 0.0 && return zero(T)
            lmp > 709.782712893384 && return _scale_partials_safe(-Inf, log_mag, -Inf)
            return convert(T, -exp(log_mag))
        end
        s_f = fp > 0.0 ? 1.0 : -1.0
        log_mag = log_pref + _safe_log_ad(fp > 0.0 ? f_val : -f_val)
        lmp = _primal_f64(log_mag)
        exp(lmp) == 0.0 && return zero(T)
        lmp > 709.782712893384 && return _scale_partials_safe(s_f * Inf, log_mag, s_f * Inf)
        return convert(T, convert(T, s_f) * exp(log_mag))
    end
    # R24-M31: Scale finite-difference step δ to Hp and distribution scale (no unit 1.0 floor)
    s_scale = let s = _dist_mean_safe(d); (isfinite(s) && s > 0.0) ? s : 1.0 end
    ref_h = Hp > 0.0 ? Hp : s_scale
    δ = max(1e-6 * ref_h, 64.0 * eps(max(abs(Hp), floatmin(Float64))))
    h_lo = Hp > δ ? (Hf - δ) : zero(Hf)
    h_hi = Hf + δ
    return -(effective_hazard(m, h_hi) - effective_hazard(m, h_lo)) / (h_hi - h_lo)
end

# ---------------------------------------------------------------------------
# Herd-Immunity Threshold & Exact Final-Size Fixed Point
# ---------------------------------------------------------------------------

"""
    herd_immunity_threshold(m::AbstractSusceptibilityMap, R0::Real) -> Float64

Exact herd-immunity threshold `HIT = 1 - L_A(H_crit)` at which the instantaneous
effective reproduction number reaches `1` under susceptibility map `m` and baseline
reproduction number `R0` (scaled so that `R_eff(0) = R0`).
Returns `0.0` when `R0 <= 1`.
"""
function herd_immunity_threshold(m::AbstractSusceptibilityMap, R0::Real)::Float64
    r0 = Float64(R0)
    (isfinite(r0) && r0 >= 0.0) || throw(ArgumentError("R0 must be finite and >= 0; got $R0."))
    if m isa HomogeneousSusceptibility
        return r0 <= 1.0 ? 0.0 : 1.0 - 1.0 / r0
    elseif m isa GammaFrailty
        return r0 <= 1.0 ? 0.0 : 1.0 - r0^(-Float64(m.k) / (Float64(m.k) + 1.0))
    end
    # Validate finite positive initial hazard BEFORE R0 <= 1 early return for consistency with laplace_final_size
    d0 = -infectivity_laplace_deriv(m, 0.0)
    if !(isfinite(d0) && d0 > 0.0)
        throw(ArgumentError("`herd_immunity_threshold` requires finite positive initial susceptibility hazard 0 < -Φ'(0) < ∞; got $d0 for `$(typeof(m))`."))
    end
    r0 <= 1.0 && return 0.0
    f(H) = r0 * (-infectivity_laplace_deriv(m, H) / d0) - 1.0
    # Bracket root H_crit > 0 using the natural 1/d0 hazard scale
    hi = max(1.0, 1.0 / d0)
    hi_cap = min(1e300, max(1e12, 1e12 / d0))
    while f(hi) > 0.0 && hi < hi_cap
        hi *= 2.0
    end
    if f(hi) > 0.0
        throw(ErrorException("`herd_immunity_threshold` failed to bracket critical cumulative hazard H_crit for `$(typeof(m))` at R0=$r0 (f($hi) = $(f(hi)))."))
    end
    H_crit = Roots.find_zero(f, (0.0, hi), Roots.Brent())
    return clamp(1.0 - Float64(survival_laplace(m, H_crit)), 0.0, 1.0)
end

function _solve_laplace_fixed_point(m::AbstractSusceptibilityMap, scale_β::Float64,
                                    s0f::Float64, i0f::Float64)
    eb = mean_infectivity(m)
    # R24-M30: Use cancellation-free _laplace_inf_drop / _safe_cdf instead of eb - infectivity_laplace(m, h)
    @inline function delta_phi(h::Float64)::Float64
        if m isa MultiHitThreshold
            return _safe_cdf(m.dist, h)
        end
        return _laplace_inf_drop(m, h)
    end
    @inline function _rhs_h(h::Float64)::Float64
        dphi = delta_phi(h)
        t1 = (s0f > 0.0 && dphi > 0.0) ? _fs_safe_prod3(scale_β, s0f, dphi) : 0.0
        t2 = (i0f > 0.0 && eb > 0.0) ? _fs_safe_prod3(scale_β, i0f, eb) : 0.0
        return t1 + t2
    end
    g(h) = _rhs_h(h) - h
    h_bound = scale_β * (s0f + i0f) * eb
    has_verified_cap = false
    if isnan(h_bound) || h_bound <= 0.0
        s_fin0 = s0f * Float64(survival_laplace(m, 0.0))
        z_fin0 = m isa MultiHitThreshold ? (s0f * _safe_cdf(m.dist, 0.0)) : (s0f * _laplace_surv_drop(m, 0.0))
        return (final_size = z_fin0, total_hazard = 0.0, susceptible_final = s_fin0)
    elseif isinf(h_bound)
        # R25-H2 / R26-H12 / R27-H4: Upper bound overflowed Float64, but an actual finite fixed point may still exist
        # (e.g. tiny delta_phi(h) or small i0f * scale_β * eb on a non-monotone/multi-hit threshold map).
        h_fin_cap = Inf
        if g(floatmax(Float64)) <= 0.0
            h_fin_cap = floatmax(Float64)
        elseif i0f > 0.0 && !is_completely_monotone(m)
            t2_base = _fs_safe_prod3(scale_β, i0f, eb)
            if isfinite(t2_base) && t2_base > 0.0
                h_try = t2_base
                for _ in 1:1100
                    if g(h_try) <= 0.0
                        h_fin_cap = h_try
                        break
                    end
                    h_next = h_try < 0.5 * floatmax(Float64) ? (2.0 * h_try) : floatmax(Float64)
                    h_next == h_try && break
                    h_try = h_next
                end
            end
        end
        if isfinite(h_fin_cap)
            h_bound = h_fin_cap
            has_verified_cap = true
        elseif i0f > 0.0 || (is_completely_monotone(m) && (let eab = mean_sus_inf_product(m); !isfinite(eab) || scale_β * s0f * eab > 1.0 end))
            s_fin_inf = s0f * Float64(survival_laplace(m, Inf))
            z_fin_inf = m isa MultiHitThreshold ? (s0f * _safe_cdf(m.dist, Inf)) : (s0f * _laplace_surv_drop(m, Inf))
            return (final_size = z_fin_inf, total_hazard = Inf, susceptible_final = s_fin_inf)
        else
            h_bound = floatmax(Float64)
        end
    end
    h_max = if has_verified_cap
        h_bound
    else
        h_max_raw = h_bound * 1.01 + 4.0 * eps(h_bound)
        isfinite(h_max_raw) ? max(floatmin(Float64), h_max_raw) : floatmax(Float64)
    end
    while g(h_max) > 0.0 && h_max < 1e300
        h_max *= 2.0
    end
    if g(h_max) > 0.0 && h_max < floatmax(Float64) && g(floatmax(Float64)) <= 0.0
        h_max = floatmax(Float64)
    end
    if g(h_max) > 0.0
        # Root exceeds Float64 range
        s_fin_inf = s0f * Float64(survival_laplace(m, Inf))
        z_fin_inf = m isa MultiHitThreshold ? (s0f * _safe_cdf(m.dist, Inf)) : (s0f * _laplace_surv_drop(m, Inf))
        return (final_size = z_fin_inf, total_hazard = Inf, susceptible_final = s_fin_inf)
    end

    h = 0.0
    if i0f > 0.0
        if is_completely_monotone(m)
            # g(0) = scale_β * i0f * eb > 0, g(h_max) <= 0, concave => unique positive root on [0, h_max]
            h = g(0.0) <= 0.0 ? 0.0 : Roots.find_zero(g, (0.0, h_max), Roots.Brent(); xatol = 0.0, xrtol = 1e-13)
        else
            # Non-monotone / multi-hit maps can have multiple roots when i0 > 0 (and near-fold
            # bottlenecks where monotone fixed-point iteration stalls slowly with g(h) > 0).
            n_lin = 512
            n_log = 256
            grid = Vector{Float64}(undef, n_lin + n_log + 2)
            grid[1] = 0.0
            @inbounds for k in 1:n_lin
                grid[1 + k] = h_max * (k / n_lin)
            end
            @inbounds for k in 1:n_log
                grid[1 + n_lin + k] = h_max * exp(-28.0 * (k / n_log))
            end
            grid[end] = h_max
            sort!(grid)

            h_scan = h_max
            g_vals = Float64[g(x) for x in grid]
            for idx_g in 2:length(grid)
                grid[idx_g] <= grid[idx_g - 1] && continue
                if g_vals[idx_g - 1] > 0.0 && g_vals[idx_g] <= 0.0
                    h_scan = Roots.find_zero(g, (grid[idx_g - 1], grid[idx_g]), Roots.Brent(); xatol = 0.0, xrtol = 1e-13)
                    break
                end
                # Refine any 3-point local valley on [grid[idx_g - 2], grid[idx_g]] via golden-section
                # minimization to catch narrow sub-grid negative dips near saddle-node folds
                if idx_g >= 3 && g_vals[idx_g - 2] >= g_vals[idx_g - 1] && g_vals[idx_g - 1] <= g_vals[idx_g] && g_vals[idx_g - 1] > 0.0
                    a_m = grid[idx_g - 2]
                    b_m = grid[idx_g]
                    if b_m > a_m
                        φ_inv = 0.6180339887498949
                        c_m = b_m - φ_inv * (b_m - a_m)
                        d_m = a_m + φ_inv * (b_m - a_m)
                        fc = g(c_m)
                        fd = g(d_m)
                        for _ in 1:64
                            if fc <= fd
                                b_m = d_m
                                d_m = c_m
                                fd = fc
                                c_m = b_m - φ_inv * (b_m - a_m)
                                fc = g(c_m)
                            else
                                a_m = c_m
                                c_m = d_m
                                fc = fd
                                d_m = a_m + φ_inv * (b_m - a_m)
                                fd = g(d_m)
                            end
                            (b_m - a_m) <= 1e-14 * max(b_m, floatmin(Float64)) && break
                        end
                        x_min = 0.5 * (a_m + b_m)
                        if g(x_min) <= 0.0
                            h_scan = Roots.find_zero(g, (grid[idx_g - 2], x_min), Roots.Brent(); xatol = 0.0, xrtol = 1e-13)
                            break
                        end
                    end
                end
            end

            F_iter(x) = scale_β * (s0f * delta_phi(x) + i0f * eb)
            h_fp = 0.0
            fp_conv = false
            for _ in 1:400
                h_nxt = F_iter(h_fp)
                if abs(h_nxt - h_fp) <= 1e-13 * max(h_nxt, floatmin(Float64))
                    h_fp = h_nxt
                    fp_conv = abs(g(h_fp)) <= 1e-10 * max(h_fp, floatmin(Float64))
                    break
                end
                h_fp = h_nxt
            end
            h = (fp_conv && h_fp < h_scan) ? h_fp : h_scan
            if !(abs(g(h)) <= 1e-8 * max(h, floatmin(Float64)))
                throw(ErrorException("_solve_laplace_fixed_point failed to certify root residual (h=$h, g(h)=$(g(h)))."))
            end
        end
    elseif is_completely_monotone(m)
        # Concave on [0, ∞): unique positive root iff g'(0) = scale_β * s0 * E[AB] - 1 > 0
        eab = mean_sus_inf_product(m)
        slope0 = isfinite(eab) ? (scale_β * s0f * eab - 1.0) : Inf
        if slope0 > 0.0
            lo = min(h_max * 0.25, isfinite(slope0) ? max(1e-12 * h_max, 0.25 * slope0) : 1e-8 * h_max)
            while lo > 1e-300 && isfinite(lo) && g(lo) <= 0.0
                lo_nxt = lo * 0.25
                lo_nxt < lo || break
                lo = lo_nxt
            end
            if isfinite(lo) && g(lo) > 0.0
                h = Roots.find_zero(g, (lo, h_max), Roots.Brent(); xatol = 0.0, xrtol = 1e-13)
            end
        end
    else
        # Non-monotone / multi-hit map at i0 = 0: h = 0 is a trivial equilibrium;
        # scan a combined linear + logarithmic grid downward from h_max and refine any
        # 3-point local maxima via golden-section search so narrow supercritical peaks
        # (near saddle-node bifurcations) are never missed.
        n_lin = 128
        n_log = 256
        grid_x = Vector{Float64}(undef, n_lin + n_log + 1)
        grid_x[1] = h_max
        @inbounds for k in 1:n_lin
            grid_x[1 + k] = h_max * (1.0 - k / (n_lin + 1))
        end
        @inbounds for k in 1:n_log
            grid_x[1 + n_lin + k] = h_max * exp(-36.0 * (k / n_log))
        end
        sort!(grid_x; rev = true)
        unique!(grid_x)
        grid_v = Float64[g(x) for x in grid_x]

        bracketed = false
        φ_inv = 0.5 * (sqrt(5.0) - 1.0)
        n_g = length(grid_x)
        for k in 1:(n_g - 1)
            if grid_v[k + 1] >= 0.0 && grid_v[k] <= 0.0
                h = Roots.find_zero(g, (grid_x[k + 1], grid_x[k]), Roots.Brent(); xatol = 0.0, xrtol = 1e-13)
                bracketed = true
                break
            end
            # Refine 3-point local maximum at grid_x[k] (descending order: grid_x[k+1] < grid_x[k] < grid_x[k-1])
            if k >= 2 && grid_v[k] < 0.0 && grid_v[k] >= grid_v[k - 1] && grid_v[k] >= grid_v[k + 1]
                a = grid_x[k + 1]
                b = grid_x[k - 1]
                c = b - φ_inv * (b - a)
                d = a + φ_inv * (b - a)
                fc = g(c)
                fd = g(d)
                for _ in 1:48
                    if fc < fd
                        a = c
                        c = d
                        fc = fd
                        d = a + φ_inv * (b - a)
                        fd = g(d)
                    else
                        b = d
                        d = c
                        fd = fc
                        c = b - φ_inv * (b - a)
                        fc = g(c)
                    end
                end
                x_peak = fc >= fd ? c : d
                v_peak = max(fc, fd)
                if v_peak >= 0.0
                    h = v_peak == 0.0 ? x_peak :
                        Roots.find_zero(g, (x_peak, grid_x[k - 1]), Roots.Brent(); xatol = 0.0, xrtol = 1e-13)
                    bracketed = true
                    break
                end
            end
        end
        h_probe = min(1e-12, h_max * 1e-12)
        if !bracketed && h_probe > 0.0 && g(h_probe) > 0.0
            h = Roots.find_zero(g, (h_probe, h_max), Roots.Brent(); xatol = 0.0, xrtol = 1e-13)
        end
    end
    s_fin = s0f * Float64(survival_laplace(m, h))
    z_fin = m isa MultiHitThreshold ? (s0f * _safe_cdf(m.dist, h)) : (s0f * _laplace_surv_drop(m, h))
    return (final_size = z_fin, total_hazard = h, susceptible_final = s_fin)
end

"""
    laplace_final_size_by_scale(m::AbstractSusceptibilityMap, scale_β::Real;
                                s0::Real = 1.0, i0::Real = 0.0)

Solve the generalized Sellke final-size equation directly in unnormalized transmission
scale `scale_β = β / γ`:
`h* = scale_β * (s0 * (E[B] - Φ(h*)) + i0 * E[B])`, `z* = s0 * (1 - L_A(h*))`.
Works for all susceptibility maps including multi-hit threshold models (`Gamma(k > 1)`,
`Weibull(α > 1)`) where `pdf(dist, 0) == 0` makes `R0`-normalized scaling undefined.
"""
function laplace_final_size_by_scale(m::AbstractSusceptibilityMap, scale_β::Real;
                                     s0::Real = 1.0, i0::Real = 0.0)
    sb = Float64(scale_β)
    s0f = Float64(s0)
    i0f = Float64(i0)
    (isfinite(sb) && sb >= 0.0) || throw(ArgumentError("scale_β must be finite and >= 0."))
    (isfinite(s0f) && 0.0 <= s0f <= 1.0 && isfinite(i0f) && i0f >= 0.0) ||
        throw(ArgumentError("Require 0 <= s0 <= 1 and i0 >= 0."))
    return _solve_laplace_fixed_point(m, sb, s0f, i0f)
end

"""
    laplace_final_size(m::AbstractSusceptibilityMap, R0::Real;
                       s0::Real = 1.0, i0::Real = 0.0)

Solve the exact generalized Sellke macroscopic final-size fixed-point equation:
- Univariate susceptibility (`B ≡ 1`, `R0 = β * E[A] / γ`):
  `h* = (R0 / E[A]) * (s0 * (1 - L_A(h*)) + i0)`, final attack rate `z* = s0 * (1 - L_A(h*))`.
- Correlated `BivariateTraitLaplace` (`R0 = β * E[A B] / γ`):
  `h* = (R0 / E[A B]) * (s0 * (E[B] - Φ(h*)) + i0 * E[B])`, `z* = s0 * (1 - L_A(h*))`.

Returns `(final_size, total_hazard, susceptible_final, hit)`.
"""
function laplace_final_size(m::AbstractSusceptibilityMap, R0::Real;
                            s0::Real = 1.0, i0::Real = 0.0)
    r0 = Float64(R0)
    s0f = Float64(s0)
    i0f = Float64(i0)
    (isfinite(r0) && r0 >= 0.0) || throw(ArgumentError("R0 must be finite and >= 0."))
    (isfinite(s0f) && 0.0 <= s0f <= 1.0 && isfinite(i0f) && i0f >= 0.0) ||
        throw(ArgumentError("Require 0 <= s0 <= 1 and i0 >= 0."))
    eab = mean_sus_inf_product(m)
    if !(isfinite(eab) && eab > 0.0)
        throw(ArgumentError("`laplace_final_size(m, R0)` requires finite positive initial susceptibility hazard 0 < E[AB] < ∞ (got $eab for `$(typeof(m))`); for singular multi-hit maps (e.g. Gamma/Weibull with shape != 1), call `laplace_final_size_by_scale(m, β / γ; s0, i0)` instead."))
    end
    scale_β = r0 / eab
    if r0 == 0.0 || (i0f == 0.0 && r0 * s0f <= 1.0 && is_completely_monotone(m))
        s_fin0 = s0f * Float64(survival_laplace(m, 0.0))
        z_fin0 = m isa MultiHitThreshold ? (s0f * _safe_cdf(m.dist, 0.0)) : (s0f * _laplace_surv_drop(m, 0.0))
        return (final_size = z_fin0, total_hazard = 0.0, susceptible_final = s_fin0,
                hit = herd_immunity_threshold(m, r0))
    end
    sol = _solve_laplace_fixed_point(m, scale_β, s0f, i0f)
    return (final_size = sol.final_size, total_hazard = sol.total_hazard,
            susceptible_final = sol.susceptible_final,
            hit = herd_immunity_threshold(m, r0))
end

# ---------------------------------------------------------------------------
# Exact Macroscopic Laplace-Sellke ODE & Non-Markovian Renewal Solvers
# ---------------------------------------------------------------------------

@inline function _laplace_surv_drop(map_s::AbstractSusceptibilityMap, h_val::Float64)::Float64
    h_val <= 0.0 && return 0.0
    if map_s isa HomogeneousSusceptibility
        return -expm1(-h_val)
    elseif map_s isa GammaFrailty
        return -expm1(-Float64(map_s.k) * Float64(_log1p_prod_ratio_safe(map_s.mean_a, h_val, map_s.k)))
    elseif map_s isa InverseGaussianFrailty
        isinf(h_val) && return 1.0
        log_r = _ig_log_r(map_s, h_val)
        log_1pr = log_r + log1p(exp(-log_r))
        log_neg_exp = log(2.0) + log(Float64(map_s.mean_a)) + log(h_val) - log_1pr
        log_neg_exp > 709.78 && return 1.0
        return -expm1(-exp(log_neg_exp))
    elseif map_s isa TweedieFrailty
        return (1.0 - Float64(map_s.p_immune)) * (-expm1(-Float64(map_s.k) * Float64(_log1p_prod_ratio_safe(map_s.mean_active, h_val, map_s.k))))
    elseif map_s isa AllOrNothingVaccine
        return (1.0 - Float64(map_s.coverage * map_s.efficacy)) * (-expm1(-h_val))
    elseif map_s isa LeakyVaccine
        c = Float64(map_s.coverage); av = 1.0 - Float64(map_s.efficacy)
        t2 = (av == 0.0 && isinf(h_val)) ? 0.0 : c * (-expm1(-av * h_val))
        return (1.0 - c) * (-expm1(-h_val)) + t2
    elseif map_s isa MultiHitThreshold
        c0 = _safe_cdf(map_s.dist, 0.0)
        return max(0.0, _safe_cdf(map_s.dist, h_val) - c0)
    elseif map_s isa BivariateTraitLaplace
        if map_s.kind === :discrete
            acc = 0.0
            @inbounds for i in eachindex(map_s.probs)
                map_s.probs[i] == 0.0 && continue
                acc += map_s.probs[i] * (-expm1(-map_s.sus_vals[i] * h_val))
            end
            return acc
        end
        return -expm1(-Float64(map_s.sus_shape) * Float64(_log1p_ratio_safe(h_val, map_s.sus_shape)))
    elseif map_s isa DegreePGF
        d_p = map_s.dist
        if d_p isa Poisson
            return -expm1(-Float64(Distributions.rate(d_p)) * (-expm1(-h_val)))
        elseif d_p isa NegativeBinomial
            r_nb, p_nb = Distributions.params(d_p)
            pf = Float64(p_nb)
            pf == 1.0 && return 0.0
            em = -expm1(-h_val)
            return -expm1(-Float64(r_nb) * Float64(_log1p_ratio_safe((1.0 - pf) * em, pf)))
        elseif d_p isa Binomial
            n_b, p_b = Distributions.params(d_p)
            n_b == 0 && return 0.0
            dec = Float64(p_b) * expm1(-h_val)
            return dec > -0.5 ? -expm1(Float64(n_b) * log1p(dec)) : max(0.0, 1.0 - Float64(survival_laplace(map_s, h_val)))
        elseif d_p isa Geometric
            pf = Float64(Distributions.succprob(d_p))
            qf = 1.0 - pf
            em = -expm1(-h_val)
            return (qf * em) / (pf + qf * em)
        else # DiscreteNonParametric
            xs = Distributions.support(d_p)
            ps = Distributions.probs(d_p)
            acc = 0.0
            @inbounds for i in eachindex(xs)
                pi = Float64(ps[i])
                pi == 0.0 && continue
                acc += pi * (-expm1(-Float64(xs[i]) * h_val))
            end
            return acc
        end
    end
    return max(0.0, Float64(survival_laplace(map_s, 0.0)) - Float64(survival_laplace(map_s, h_val)))
end

@inline function _laplace_inf_drop(map_s::AbstractSusceptibilityMap, h_val::Float64)::Float64
    h_val <= 0.0 && return 0.0
    if map_s isa BivariateTraitLaplace
        if map_s.kind === :discrete
            acc = 0.0
            @inbounds for i in eachindex(map_s.probs)
                map_s.probs[i] == 0.0 && continue
                acc += map_s.probs[i] * map_s.inf_vals[i] * (-expm1(-map_s.sus_vals[i] * h_val))
            end
            return acc
        end
        k_b = Float64(map_s.sus_shape)
        lg = Float64(_log1p_ratio_safe(h_val, k_b))
        return Float64(map_s.inf_mean) * ((1.0 - Float64(map_s.corr)) * (-expm1(-k_b * lg)) +
                                          Float64(map_s.corr) * (-expm1(-(k_b + 1.0) * lg)))
    end
    return _laplace_surv_drop(map_s, h_val)
end

"""
    laplace_sellke_ode(m::AbstractSusceptibilityMap, β::Real, γ::Real, tspan;
                       S0 = 1.0, I0 = 1e-3, dt = 0.05)

Exact low-dimensional macroscopic Sellke trajectory for Markovian recovery rate `γ`
and arbitrary susceptibility map `m` (including `GammaFrailty`, `InverseGaussianFrailty`,
`TweedieFrailty`, vaccines, `DegreePGF`, `MultiHitThreshold`, and correlated
`BivariateTraitLaplace`!):
- `dH/dt = β * I_eff`
- `dI_eff/dt = -S0 * Φ'(H) * β * I_eff - γ * I_eff`
- `S(t) = S0 * L_A(H(t))`, `R(t) = (S0 + I0) - S(t) - I(t)`

Returns `(t, S, I, I_eff, R, H, h_eff)`.
"""
function laplace_sellke_ode(m::AbstractSusceptibilityMap, β::Real, γ::Real,
                            tspan::Tuple{Real, Real};
                            S0::Real = 1.0, I0::Real = 1e-3, dt::Real = 0.05)
    βf, γf = Float64(β), Float64(γ)
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    s0f, i0f, dtf = Float64(S0), Float64(I0), Float64(dt)
    (isfinite(βf) && βf >= 0.0 && isfinite(γf) && γf > 0.0) ||
        throw(ArgumentError("laplace_sellke_ode requires β >= 0 and γ > 0."))
    (isfinite(t0) && isfinite(t1) && t1 >= t0 && dtf > 0.0) ||
        throw(ArgumentError("Invalid tspan or dt."))
    (s0f >= 0.0 && i0f >= 0.0) || throw(ArgumentError("S0 and I0 must be >= 0."))

    n_steps = max(1, ceil(Int, (t1 - t0) / dtf))
    h_grid = (t1 - t0) / n_steps
    ts = Vector{Float64}(undef, n_steps + 1)
    S_vec = Vector{Float64}(undef, n_steps + 1)
    I_vec = Vector{Float64}(undef, n_steps + 1)
    Ieff_vec = Vector{Float64}(undef, n_steps + 1)
    R_vec = Vector{Float64}(undef, n_steps + 1)
    H_vec = Vector{Float64}(undef, n_steps + 1)
    heff_vec = Vector{Float64}(undef, n_steps + 1)

    eb = mean_infectivity(m)
    H = 0.0
    # Account for any instantaneous threshold-0 mass (e.g. MultiHitThreshold with atom at 0)
    s0_surv0 = s0f * Float64(survival_laplace(m, 0.0))
    i0_tot = i0f + max(0.0, s0f - s0_surv0)
    # Relative singularity-free conservation coordinates (preserves arbitrarily small I0 without 1 + I0 cancellation):
    #   W_c(t) = I_count(t) - S0 * (L_A(0) - L_A(H(t)))    => dW_c/dt = -γ * I_count,  W_c(0) = i0_tot
    #   W_e(t) = I_eff(t)   - S0 * (Φ(0)   - Φ(H(t)))      => dW_e/dt = -γ * I_eff,    W_e(0) = i0_tot * E[B]
    #   dH/dt  = β * I_eff
    W_c = i0_tot
    W_e = i0_tot * eb

    # Sub-step for numerical stability when rates are large (guard non-finite E[AB] e.g. Weibull(0.5))
    eab = mean_sus_inf_product(m)
    rate_est = (isfinite(eab) && eab > 0.0) ? (βf * (s0f * eab + i0f * eb) + γf) : (βf * (s0f + i0f) * eb + γf)
    sub_f = _lr_safe_prod2(h_grid, rate_est) / 0.1
    sub = (!isfinite(sub_f) || sub_f >= 10_000.0) ? 10_000 : max(1, ceil(Int, sub_f))
    hs = h_grid / sub
    if _lr_safe_prod2(γf, hs) > 2.5
        throw(ArgumentError("laplace_sellke_ode: step size dt=$dt requires too many RK4 substeps for recovery rate γ=$γf (γ * hs = $(_lr_safe_prod2(γf, hs)) > 2.5); pass a smaller dt."))
    end
    hs_β = _lr_safe_prod2(hs, βf)
    hs_γ = _lr_safe_prod2(hs, γf)

    @inline function rhs_step(h_val, wc_val, we_val)
        ic = max(0.0, wc_val + s0f * _laplace_surv_drop(m, h_val))
        ie = max(0.0, we_val + s0f * _laplace_inf_drop(m, h_val))
        return hs_β * ie, -hs_γ * ic, -hs_γ * ie
    end

    t_grid = range(t0, t1; length = n_steps + 1)
    for n in 0:n_steps
        ts[n + 1] = t_grid[n + 1]
        S_cur = s0f * Float64(survival_laplace(m, H))
        drop_cur = s0f * _laplace_surv_drop(m, H)
        I_cur = max(0.0, W_c + drop_cur)
        Ieff_cur = max(0.0, W_e + s0f * _laplace_inf_drop(m, H))
        S_vec[n + 1] = S_cur
        I_vec[n + 1] = I_cur
        Ieff_vec[n + 1] = Ieff_cur
        R_vec[n + 1] = max(0.0, (i0_tot + drop_cur) - I_cur)
        H_vec[n + 1] = H
        heff_vec[n + 1] = Float64(effective_hazard(m, H))
        n == n_steps && break
        for _ in 1:sub
            k1H, k1Wc, k1We = rhs_step(H, W_c, W_e)
            k2H, k2Wc, k2We = rhs_step(max(0.0, H + 0.5 * k1H), W_c + 0.5 * k1Wc, W_e + 0.5 * k1We)
            k3H, k3Wc, k3We = rhs_step(max(0.0, H + 0.5 * k2H), W_c + 0.5 * k2Wc, W_e + 0.5 * k2We)
            k4H, k4Wc, k4We = rhs_step(max(0.0, H + k3H), W_c + k3Wc, W_e + k3We)
            H = max(H, H + (k1H / 6.0 + k2H / 3.0 + k3H / 3.0 + k4H / 6.0))
            W_c = W_c + (k1Wc / 6.0 + k2Wc / 3.0 + k3Wc / 3.0 + k4Wc / 6.0)
            W_e = W_e + (k1We / 6.0 + k2We / 3.0 + k3We / 3.0 + k4We / 6.0)
        end
    end
    return (t = ts, S = S_vec, I = I_vec, I_eff = Ieff_vec, R = R_vec, H = H_vec, h_eff = heff_vec)
end

"""
    laplace_renewal_trajectory(m::AbstractSusceptibilityMap, β::Real,
                               dwell_dist::UnivariateDistribution, tspan;
                               S0 = 1.0, I0 = 1e-3, dt = 0.05,
                               infectivity = nothing)

Exact non-Markovian continuum Sellke / Kermack–McKendrick renewal trajectory combining
an arbitrary susceptibility Laplace transform `m` with an arbitrary infectious-period
distribution `dwell_dist` (e.g. `Gamma`, `Weibull`, `LogNormal`, `Dirac`, `Exponential`)
and optional age-of-infection multiplier `infectivity(age)`.

Solves the Volterra system:
`S(t) = S0 * L_A(H(t))`,
`I(t) = I0 * F̄_τ(t) + ∫_0^t F̄_τ(t - u) (-dS/du) du`,
`dH/dt = β * I_eff(t)`
via second-order midpoint/trapezoidal Volterra quadrature with fixed-point iteration.
Returns `(t, S, I, I_eff, R, H, h_eff)`.
"""
function laplace_renewal_trajectory(m::AbstractSusceptibilityMap, β::Real,
                                    dwell_dist::UnivariateDistribution,
                                    tspan::Tuple{Real, Real};
                                    S0::Real = 1.0, I0::Real = 1e-3,
                                    R0::Real = 0.0,
                                    dt::Real = 0.05,
                                    infectivity = nothing)
    βf = Float64(β)
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    s0f, i0f, r0f, dtf = Float64(S0), Float64(I0), Float64(R0), Float64(dt)
    (isfinite(βf) && βf >= 0.0) || throw(ArgumentError("β must be finite and >= 0."))
    (isfinite(t0) && isfinite(t1) && t1 >= t0 && dtf > 0.0) ||
        throw(ArgumentError("Invalid tspan or dt."))
    (s0f >= 0.0 && i0f >= 0.0 && r0f >= 0.0) || throw(ArgumentError("S0, I0, and R0 must be >= 0."))

    n_steps = max(1, ceil(Int, (t1 - t0) / dtf))
    h = (t1 - t0) / n_steps
    ts = collect(range(t0, t1; length = n_steps + 1))

    # Precompute survival kernel F̄_τ(a) and infectivity-weighted kernel K(a) at grid & half-grid lags
    @inline function surv_at(a::Float64)::Float64
        a < 0.0 && return 1.0
        if dwell_dist isa Dirac
            return a < Float64(dwell_dist.value) ? 1.0 : 0.0
        end
        return _safe_ccdf(dwell_dist, a)
    end
    @inline function inf_kern(a::Float64)::Float64
        sv = surv_at(a)
        infectivity === nothing && return sv
        return sv * Float64(infectivity(a))
    end

    # R24-M24 / R25-M19: Overflow-safe midpoints directly from a_grid
    a_grid = range(0.0, t1 - t0; length = n_steps + 1)
    a_mid = Float64[_safe_midpoint(Float64(a_grid[k]), Float64(a_grid[k + 1])) for k in 1:n_steps]
    S_kern_half = Float64[surv_at(a) for a in a_mid]
    K_kern_half = Float64[inf_kern(a) for a in a_mid]
    S_init = Float64[surv_at(a) for a in a_grid]
    K_init = Float64[inf_kern(a) for a in a_grid]

    eb = mean_infectivity(m)
    S_vec = Vector{Float64}(undef, n_steps + 1)
    I_vec = Vector{Float64}(undef, n_steps + 1)
    Ieff_vec = Vector{Float64}(undef, n_steps + 1)
    R_vec = Vector{Float64}(undef, n_steps + 1)
    H_vec = Vector{Float64}(undef, n_steps + 1)
    heff_vec = Vector{Float64}(undef, n_steps + 1)

    dC_count = zeros(Float64, n_steps)  # new infection counts in interval (t_{k-1}, t_k]
    dC_eff = zeros(Float64, n_steps)    # new tilted infectivity mass in (t_{k-1}, t_k]

    # R24-M24: Align S(0), I(0), R(0) with survival_laplace(m, 0.0) so zero-atom MultiHitThreshold
    # conserves S(t) + I(t) + R(t) == S0 + I0 + R0 at every step including t = 0.
    s0_surv0 = s0f * Float64(survival_laplace(m, 0.0))
    i0_tot = i0f + max(0.0, s0f - s0_surv0)

    H_vec[1] = 0.0
    S_vec[1] = s0_surv0
    I_vec[1] = i0_tot * S_init[1]
    Ieff_vec[1] = i0_tot * eb * K_init[1]
    R_vec[1] = r0f + i0_tot * (1.0 - S_init[1])
    heff_vec[1] = Float64(effective_hazard(m, 0.0))

    C_count_prev = 0.0
    C_eff_prev = 0.0

    for n in 1:n_steps
        # History contributions from intervals 1..(n-1) at time t_n
        hist_I = i0_tot * S_init[n + 1]
        hist_Ieff = i0_tot * eb * K_init[n + 1]
        @inbounds for j in 1:(n - 1)
            lag_idx = n - j + 1
            hist_I += dC_count[j] * S_kern_half[lag_idx]
            hist_Ieff += dC_eff[j] * K_kern_half[lag_idx]
        end

        H_prev = H_vec[n]
        Ieff_prev = Ieff_vec[n]
        # R25-M20: Combine h * βf in exponent-safe product before halving so subnormal h * huge β doesn't underflow
        hβ = _lr_safe_prod2(h, βf)
        # Predictor-corrector fixed-point iteration for H_n with certified scalar-root fallback (R25-H16)
        H_cur = H_prev + hβ * Ieff_prev
        I_cur = hist_I
        Ieff_cur = hist_Ieff
        dCc = 0.0
        dCe = 0.0
        fp_converged = false
        for _ in 1:30
            C_count_cur = s0f * _laplace_surv_drop(m, H_cur)
            C_eff_cur = s0f * _laplace_inf_drop(m, H_cur)
            dCc = max(0.0, C_count_cur - C_count_prev)
            dCe = max(0.0, C_eff_cur - C_eff_prev)
            I_cur = hist_I + dCc * S_kern_half[1]
            Ieff_cur = hist_Ieff + dCe * K_kern_half[1]
            H_next = H_prev + 0.5 * hβ * (Ieff_prev + Ieff_cur)
            if abs(H_next - H_cur) <= 1e-12 * max(H_next, floatmin(Float64))
                H_cur = H_next
                fp_converged = true
                break
            end
            H_cur = H_next
        end
        if !fp_converged && isfinite(hβ) && hβ > 0.0
            @inline function _ren_step_res(Hv::Float64)::Float64
                Ce = s0f * _laplace_inf_drop(m, Hv)
                Ie = hist_Ieff + max(0.0, Ce - C_eff_prev) * K_kern_half[1]
                return (H_prev + 0.5 * hβ * (Ieff_prev + Ie)) - Hv
            end
            H_lo_b = H_prev
            H_hi_b = H_prev + 0.5 * hβ * (Ieff_prev + hist_Ieff + max(0.0, s0f * eb - C_eff_prev) * K_kern_half[1])
            if isfinite(H_hi_b) && H_hi_b > H_lo_b && _ren_step_res(H_lo_b) >= 0.0 && _ren_step_res(H_hi_b) <= 0.0
                H_cur = Roots.find_zero(_ren_step_res, (H_lo_b, H_hi_b), Roots.Brent(); xatol = 0.0, xrtol = 1e-13)
            end
        end
        C_count_cur = s0f * _laplace_surv_drop(m, H_cur)
        C_eff_cur = s0f * _laplace_inf_drop(m, H_cur)
        dCc = max(0.0, C_count_cur - C_count_prev)
        dCe = max(0.0, C_eff_cur - C_eff_prev)
        dC_count[n] = dCc
        dC_eff[n] = dCe
        C_count_prev = C_count_cur
        C_eff_prev = C_eff_cur

        H_vec[n + 1] = H_cur
        S_vec[n + 1] = s0f * Float64(survival_laplace(m, H_cur))
        I_vec[n + 1] = max(0.0, hist_I + dCc * S_kern_half[1])
        Ieff_vec[n + 1] = max(0.0, hist_Ieff + dCe * K_kern_half[1])
        R_vec[n + 1] = max(0.0, r0f + (i0_tot + C_count_cur) - I_vec[n + 1])
        heff_vec[n + 1] = Float64(effective_hazard(m, H_cur))
    end
    return (t = ts, S = S_vec, I = I_vec, I_eff = Ieff_vec, R = R_vec, H = H_vec, h_eff = heff_vec)
end

# ---------------------------------------------------------------------------
# Dual Laplace Transform on Dwell Times: L_τ(s), Extinction & Euler–Lotka
# ---------------------------------------------------------------------------

"""
    dwell_laplace(d::UnivariateDistribution, s::Real) -> Float64

Exact Laplace transform `L_τ(s) = E[exp(-s τ)]` for `s >= 0` (closed-form for
`Exponential`, `Gamma`, `Erlang`, `Dirac`, `InverseGaussian`, `DiscreteNonParametric`,
and quantile Gauss–Legendre quadrature for general nonnegative distributions).
"""
function dwell_laplace(d::UnivariateDistribution, s::Real)::Float64
    sf = Float64(s)
    isfinite(sf) || throw(DomainError(sf, "s must be finite."))
    sf == 0.0 && return 1.0
    if d isa Exponential
        θ = Float64(Distributions.scale(d))
        if sf > 0.0
            log_sθ = log(sf) + log(θ)
            return log_sθ > 40.0 ? exp(-log_sθ) : (1.0 / (1.0 + exp(log_sθ)))
        end
        (1.0 + sf * θ) > 0.0 || return Inf
        return 1.0 / (1.0 + sf * θ)
    elseif d isa Gamma || d isa Erlang
        α, θ = Float64(Distributions.shape(d)), Float64(Distributions.scale(d))
        if sf > 0.0
            log_sθ = log(sf) + log(θ)
            l1p = log_sθ > 40.0 ? log_sθ : log1p(exp(log_sθ))
            return exp(-α * l1p)
        else
            sθ = sf * θ
            (1.0 + sθ) > 0.0 || return Inf
            return exp(-α * log1p(sθ))
        end
    elseif d isa Dirac
        return exp(-sf * Float64(d.value))
    elseif d isa InverseGaussian
        μ, λ = Float64(Distributions.mean(d)), Float64(Distributions.shape(d))
        sf == 0.0 && return 1.0
        log_u = log(2.0) + 2.0 * log(μ) + log(abs(sf)) - log(λ)
        if sf > 0.0 && log_u > 60.0
            log_term = 0.5 * (log(2.0) + log(λ) + log(sf))
            log_term > 709.78 && return 0.0
            return exp(λ / μ - exp(log_term))
        elseif sf < 0.0 && log_u > 0.0
            return Inf
        end
        u = sign(sf) * exp(log_u)
        (1.0 + u) >= 0.0 || return Inf
        denom = 1.0 + sqrt(1.0 + u)
        log_abs_exp = log(2.0) + log(abs(sf)) + log(μ) - log(denom)
        if log_abs_exp > 709.78
            return sf > 0.0 ? 0.0 : Inf
        end
        return exp(-sign(sf) * exp(log_abs_exp))
    elseif d isa Poisson
        λ = Float64(Distributions.rate(d))
        λ == 0.0 && return 1.0
        return exp(λ * expm1(-sf))
    elseif d isa Bernoulli
        p = Float64(Distributions.succprob(d))
        p == 0.0 && return 1.0
        return (1.0 - p) + p * exp(-sf)
    elseif d isa Binomial
        n = Distributions.ntrials(d)
        p = Float64(Distributions.succprob(d))
        (n == 0 || p == 0.0) && return 1.0
        p == 1.0 && return exp(-sf * Float64(n))
        term = p * expm1(-sf)
        term <= -1.0 && return 0.0
        return exp(Float64(n) * log1p(term))
    elseif d isa Geometric
        p = Float64(Distributions.succprob(d))
        p == 1.0 && return 1.0
        denom = p - (1.0 - p) * expm1(-sf)
        return denom > 0.0 ? (p / denom) : Inf
    elseif d isa NegativeBinomial
        r = Float64(Distributions.params(d)[1])
        p = Float64(Distributions.succprob(d))
        (r == 0.0 || p == 1.0) && return 1.0
        q = 1.0 - p
        if sf >= 0.0
            return exp(-r * _log1p_ratio_safe(q * (-expm1(-sf)), p))
        end
        denom = p - q * expm1(-sf)
        return denom > 0.0 ? exp(r * (log(p) - log(denom))) : Inf
    elseif d isa LogNormal && Float64(d.σ) == 0.0
        sf == 0.0 && return 1.0
        sv = exp(log(abs(sf)) + Float64(d.μ))
        return sf > 0.0 ? exp(-sv) : exp(sv)
    elseif d isa Uniform
        a, b = Float64(Distributions.minimum(d)), Float64(Distributions.maximum(d))
        Δ = b - a
        Δ == 0.0 && return exp(-sf * a)
        x = sf * Δ
        if !isfinite(x)
            return sf > 0.0 ? 0.0 : Inf
        elseif abs(x) < 1e-7
            return exp(-sf * (a + 0.5 * Δ))
        elseif sf > 0.0
            return exp(-sf * a) * (-expm1(-x)) / x
        else
            return exp(-sf * b) * (-expm1(x)) / (-x)
        end
    elseif d isa DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        acc = 0.0
        @inbounds for i in eachindex(xs)
            ps[i] == 0.0 && continue
            acc += ps[i] * exp(-sf * Float64(xs[i]))
        end
        return acc
    elseif d isa Weibull
        α, θ = Float64(Distributions.shape(d)), Float64(Distributions.scale(d))
        if α == 1.0
            if sf > 0.0
                log_sθ = log(sf) + log(θ)
                return log_sθ > 40.0 ? exp(-log_sθ) : (1.0 / (1.0 + exp(log_sθ)))
            else
                return (1.0 + sf * θ) > 0.0 ? 1.0 / (1.0 + sf * θ) : Inf
            end
        elseif sf < 0.0 && α < 1.0
            return Inf
        end
        log_abs_sθ = log(abs(sf)) + log(θ)
        inv_α = 1.0 / α
        if sf > 0.0 && α < 0.5
            # Stretched-exponential regime (0 < α < 0.5, s > 0):
            # Substitute t = (T / θ)^α ~ Exp(1) => E[exp(-s T)] = ∫_0^∞ exp(-t - sθ * t^(1/α)) dt.
            # Split at crossover t_c = (sθ)^(-α) computed in log-domain so s=1e200, θ=1e200 never overflows!
            log_tc = -α * log_abs_sθ
            if log_tc < -705.0
                return 0.0
            end
            t_c = exp(log_tc)
            if t_c >= 50.0
                val = _adapt_gl_quad(t -> exp(-t - exp(log_abs_sθ + inv_α * log(max(t, 1e-300)))),
                                     0.0, 50.0; rtol = 1e-13, atol = 1e-15, maxdepth = 14)
                return clamp(val, 0.0, 1.0)
            end
            # Part 1: ∫_0^{t_c} exp(-t - (t / t_c)^(1/α)) dt
            f_bulk(t::Float64) = begin
                t <= 0.0 && return 1.0
                u = t / t_c
                p = inv_α * log(u)
                return p < -700.0 ? exp(-t) : exp(-t - exp(p))
            end
            t_mid = α < 0.05 ? t_c * max(0.0, 1.0 - 10.0 * α) : 0.0
            val_bulk = if t_mid > 0.0 && t_mid < t_c
                _adapt_gl_quad(f_bulk, 0.0, t_mid; rtol = 1e-13, atol = 0.0, maxdepth = 14) +
                _adapt_gl_quad(f_bulk, t_mid, t_c; rtol = 1e-13, atol = 0.0, maxdepth = 14)
            else
                _adapt_gl_quad(f_bulk, 0.0, t_c; rtol = 1e-13, atol = 0.0, maxdepth = 14)
            end
            # Part 2: x = sθ * t^(1/α) ∈ [1, ∞) => ∫_1^∞ α * t_c * x^(α - 1) * exp(-t_c * x^α - x) dx
            f_tail(x::Float64) = α * t_c * (x^(α - 1.0)) * exp(-t_c * (x^α) - x)
            val_tail = _adapt_gl_quad(f_tail, 1.0, 5.0; rtol = 1e-13, atol = 0.0, maxdepth = 14) +
                       _adapt_gl_quad(f_tail, 5.0, 45.0; rtol = 1e-13, atol = 0.0, maxdepth = 14)
            return clamp(val_bulk + val_tail, 0.0, 1.0)
        end

        # Smooth, singularity-free Gumbel log-Weibull change of variable z = α * log(T / θ):
        # E[exp(-s T)] = ∫_{-∞}^{∞} exp(z - exp(z) - s θ exp(z / α)) dz
        # Use log-domain exponents so s = 1e100..1e300 never suffers 0 * Inf = NaN!
        z_star = 0.0
        local ϕ, dϕ, d2ϕ
        if sf > 0.0
            log_sθ = log_abs_sθ
            log_sθ_α = log_sθ - log(α)
            ϕ = z -> z - exp(z) - exp(log_sθ + z * inv_α)
            dϕ = z -> 1.0 - exp(z) - exp(log_sθ_α + z * inv_α)
            d2ϕ = z -> -exp(z) - inv_α * exp(log_sθ_α + z * inv_α)
            # Exact asymptotic upper bracket: at z_guess = min(0, -α * max(0, log_sθ_α)), dϕ(z_guess) <= 0
            z_guess = min(0.0, -α * max(0.0, log_sθ_α))
            z_hi = z_guess
            # R25-M50: Start with O(1) bracket width so huge α (e.g. 1e100) never starts with 1e100-wide bracket
            step_lo = 1.0
            z_lo = z_guess - step_lo
            while dϕ(z_lo) <= 0.0 && step_lo < max(1e6, 4.0 * α)
                step_lo *= 2.0
                z_lo = z_guess - step_lo
            end
            z_star = 0.5 * (z_lo + z_hi)
            for _ in 1:60
                f_val = dϕ(z_star)
                abs(f_val) <= 1e-14 && break
                if f_val > 0.0
                    z_lo = z_star
                else
                    z_hi = z_star
                end
                df_val = d2ϕ(z_star)
                z_new = (isfinite(df_val) && df_val < -1e-30) ? (z_star - f_val / df_val) : 0.5 * (z_lo + z_hi)
                if !(z_lo < z_new < z_hi)
                    z_new = 0.5 * (z_lo + z_hi)
                end
                z_star = z_new
            end
        else
            # sf < 0 and α > 1: unique root of 1 - exp(z) + exp(log_c_α + z / α) = 0 on [z_lo, ∞)
            log_c = log_abs_sθ
            log_c_α = log_c - log(α)
            ϕ = z -> z - exp(z) + exp(log_c + z * inv_α)
            dϕ = z -> 1.0 - exp(z) + exp(log_c_α + z * inv_α)
            d2ϕ = z -> -exp(z) + inv_α * exp(log_c_α + z * inv_α)
            z_lo = α * (log_c_α - log(α)) / (α - 1.0)
            z_hi = max(z_lo + 1.0, 1.0)
            while dϕ(z_hi) >= 0.0 && z_hi < 700.0
                z_hi = z_hi > 0.0 ? z_hi * 2.0 : 1.0
            end
            if !isfinite(z_hi) || dϕ(z_hi) >= 0.0
                return Inf
            end
            z_star = 0.5 * (z_lo + z_hi)
            for _ in 1:60
                f_val = dϕ(z_star)
                abs(f_val) <= 1e-14 && break
                if f_val > 0.0
                    z_lo = z_star
                else
                    z_hi = z_star
                end
                df_val = d2ϕ(z_star)
                z_new = (isfinite(df_val) && df_val < -1e-30) ? (z_star - f_val / df_val) : 0.5 * (z_lo + z_hi)
                if !(z_lo < z_new < z_hi)
                    z_new = 0.5 * (z_lo + z_hi)
                end
                z_star = z_new
            end
        end

        M = ϕ(z_star)
        if isnan(M)
            return NaN
        elseif M == -Inf
            return 0.0
        elseif M > 715.0
            return Inf
        end
        curv = -d2ϕ(z_star)
        σ_z = (isfinite(curv) && curv > 1e-12) ? (1.0 / sqrt(curv)) : 1.0
        # Exponentially convergent composite trapezoidal rule on (-∞, ∞)
        h_z = clamp(min(0.2 * σ_z, 0.2 * α), 1e-4, 0.2)
        acc = 1.0  # exp(ϕ(z_star) - M)
        # Sweep right until ϕ(z) - M < -42
        z_cur = z_star
        for _ in 1:20000
            z_cur += h_z
            pv = ϕ(z_cur) - M
            (!isfinite(pv) || pv < -42.0) && break
            acc += exp(pv)
        end
        # Sweep left until ϕ(z) - M < -42
        z_cur = z_star
        for _ in 1:20000
            z_cur -= h_z
            pv = ϕ(z_cur) - M
            (!isfinite(pv) || pv < -42.0) && break
            acc += exp(pv)
        end
        log_res = M + log(acc * h_z)
        res = log_res > 709.782712893384 ? Inf : exp(log_res)
        return sf >= 0.0 ? min(1.0, res) : res
    elseif d isa Distributions.LocationScale
        μ_ls = Float64(d.μ)
        σ_ls = Float64(d.σ)
        σ_ls == 0.0 && return exp(-sf * μ_ls)
        if d.ρ isa Dirac
            return exp(-sf * (μ_ls + σ_ls * Float64(d.ρ.value)))
        end
        if d.ρ isa DiscreteNonParametric
            xs = Distributions.support(d.ρ)
            ps = Distributions.probs(d.ρ)
            acc_ls = 0.0
            @inbounds for i in eachindex(xs)
                ps[i] == 0.0 && continue
                acc_ls += ps[i] * exp(-sf * (μ_ls + σ_ls * Float64(xs[i])))
            end
            return acc_ls
        end
        pref = exp(-sf * μ_ls)
        s_inner = sf * σ_ls
        if !isfinite(s_inner)
            return _dwell_laplace_generic(d, sf)
        end
        inner = dwell_laplace(d.ρ, s_inner)
        if (isinf(pref) && !(inner >= 1.0)) ||
           (isinf(inner) && !(pref >= 1.0)) ||
           (pref < floatmin(Float64) && inner > 1.0) ||
           (inner < floatmin(Float64) && pref > 1.0)
            return _dwell_laplace_generic(d, sf)
        end
        return pref * inner
    elseif d isa Distributions.Censored
        u = d.uncensored
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        if isfinite(lo) && isfinite(hi) && lo >= hi
            return exp(-sf * lo)
        end
        umin = try Float64(Distributions.minimum(u)) catch; -Inf end
        umax = try Float64(Distributions.maximum(u)) catch; Inf end
        if lo <= umin && hi >= umax
            return dwell_laplace(u, sf)
        end
        if _is_integer_lattice_dist(d)
            return _dwell_laplace_generic(d, sf)
        end
        p_lo = isfinite(lo) ? _safe_cdf(u, lo) : 0.0
        p_hi = isfinite(hi) ? _surv_inclusive_comp(u, hi) : 0.0
        acc_c = 0.0
        if p_lo > 0.0
            acc_c += p_lo * exp(-sf * lo)
        end
        if p_hi > 0.0
            acc_c += p_hi * exp(-sf * hi)
        end
        p_mid = if isfinite(lo) && isfinite(hi)
            max(0.0, _safe_ccdf(u, lo) - p_hi)
        elseif isfinite(lo)
            _safe_ccdf(u, lo)
        else
            max(0.0, 1.0 - p_hi)
        end
        if p_mid > 0.0
            if !_dist_has_atoms(u)
                t_lo = isfinite(lo) ? lo : nothing
                t_hi = isfinite(hi) ? hi : nothing
                acc_c += p_mid * dwell_laplace(Distributions.truncated(u, t_lo, t_hi), sf)
            else
                if !isfinite(hi) && sf < 0.0 && isinf(dwell_laplace(u, sf))
                    return Inf
                end
                if isfinite(lo) && isfinite(hi) && _is_integer_discrete_dist(u)
                    k_lo = floor(Int, lo) + 1
                    k_hi = ceil(Int, hi) - 1
                    if k_lo <= k_hi && (k_hi - k_lo) <= 10_000
                        for k in k_lo:k_hi
                            pk = Float64(Distributions.pdf(u, k))
                            pk > 0.0 && (acc_c += pk * exp(-sf * Float64(k)))
                        end
                        return acc_c
                    end
                end
                # Integrate quantile of u over open probability window (p_lo, 1 - p_hi)
                u_a = p_lo
                u_b = isfinite(hi) ? (1.0 - p_hi) : min(1.0 - 1e-12, max(p_lo, 0.99))
                if u_b > u_a
                    f_uc(q::Float64) = begin
                        qv = _safe_quantile(u, q)
                        val = exp(-sf * qv)
                        isfinite(val) ? val : Inf
                    end
                    acc_c += _adapt_gl_quad(f_uc, u_a, u_b; rtol = 1e-12, atol = 0.0, maxdepth = 12)
                end
                if !isfinite(hi)
                    t_start = max(-log(max(1.0 - u_b, 1e-300)), -_safe_logccdf(u, lo))
                    gl_x = (-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526)
                    gl_w = ( 0.3478548451374538,  0.6521451548625461, 0.6521451548625461, 0.3478548451374538)
                    t_cur = t_start
                    dt_t = 1.5
                    max_p = sf < 0.0 ? 400 : 24
                    for j in 1:max_p
                        mid = t_cur + 0.5 * dt_t
                        half = 0.5 * dt_t
                        panel = 0.0
                        for q in 1:4
                            t = mid + half * gl_x[q]
                            qv = t < 35.0 ? _safe_quantile(u, -expm1(-t); e = t) : _inv_logccdf_safe(u, -t)
                            if !isfinite(qv) && t < 35.0
                                qv = _inv_logccdf_safe(u, -t)
                            end
                            val = isinf(qv) ? ((sf > 0.0 && qv > 0.0) ? 0.0 : Inf) : exp(-sf * qv - t)
                            isfinite(val) || return Inf
                            panel += half * gl_w[q] * val
                        end
                        acc_c += panel
                        t_cur += dt_t
                        if j >= 24 && panel <= 1e-14 * max(1.0, acc_c)
                            break
                        end
                    end
                end
            end
        end
        return acc_c
    elseif d isa Distributions.MixtureModel
        ps = Distributions.probs(d)
        cs = Distributions.components(d)
        acc_m = 0.0
        for i in eachindex(cs)
            pi = Float64(ps[i])
            pi > 0.0 || continue
            acc_m += pi * dwell_laplace(cs[i], sf)
        end
        return acc_m
    elseif d isa Distributions.Truncated
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        umin = try Float64(Distributions.minimum(d.untruncated)) catch; -Inf end
        umax = try Float64(Distributions.maximum(d.untruncated)) catch; Inf end
        if lo <= umin && hi >= umax
            return dwell_laplace(d.untruncated, sf)
        end
        if d.untruncated isa Exponential
            θ = Float64(Distributions.scale(d.untruncated))
            lo_eff = max(0.0, lo)
            if !isfinite(hi)
                if sf > 0.0
                    log_sθ = log(sf) + log(θ)
                    l1p = log_sθ > 40.0 ? log_sθ : log1p(exp(log_sθ))
                    return exp(-l1p - sf * lo_eff)
                end
                one_p_st = 1.0 + sf * θ
                one_p_st <= 0.0 && return Inf
                return (1.0 / one_p_st) * exp(-sf * lo_eff)
            else
                Δ = hi - lo_eff
                Δ <= 0.0 && return exp(-sf * lo_eff)
                λΔ = Δ / θ
                αΔ = λΔ + sf * Δ
                # R25-M49: Cancellation- and overflow-free ratio exp(-sf*lo) * [(1-exp(-αΔ))/αΔ] / [(1-exp(-λΔ))/λΔ]
                @inline function _phi_expm1(x::Float64)::Float64
                    abs(x) < 1e-7 && return 1.0 - 0.5 * x + (x * x) / 6.0
                    return x > 0.0 ? (-expm1(-x) / x) : (expm1(-x) / (-x))
                end
                if isfinite(αΔ) && αΔ >= -700.0 && isfinite(λΔ)
                    num_r = _phi_expm1(αΔ)
                    den_r = _phi_expm1(λΔ)
                    if isfinite(num_r) && isfinite(den_r) && den_r > 0.0
                        return exp(-sf * lo_eff) * (num_r / den_r)
                    end
                end
                # R26-M13: Overflow-safe log-domain evaluation when λΔ or αΔ overflows Float64 or αΔ < -700
                if sf >= 0.0 && (isinf(λΔ) || λΔ > 700.0)
                    log_sθ = sf > 0.0 ? (log(sf) + log(θ)) : -Inf
                    l1p = sf == 0.0 ? 0.0 : (log_sθ > 40.0 ? log_sθ : log1p(exp(log_sθ)))
                    return exp(-sf * lo_eff - l1p)
                end
                log_λΔ = log(Δ) - log(θ)
                log_den = (isinf(λΔ) || λΔ > 40.0) ? (-log_λΔ) : log(_phi_expm1(λΔ))
                if sf >= 0.0
                    # λΔ <= 700, so αΔ overflowed due to sf * Δ == Inf
                    log_αΔ = log(sf) + log(Δ)
                    return exp(-sf * lo_eff - log_αΔ - log_den)
                end
                # sf < 0.0
                s_theta = sf * θ
                if isinf(s_theta) || s_theta < -1.0
                    # αΔ < 0: if -αΔ overflows Float64, (-αΔ) dominates log(-αΔ) and -log_den -> +Inf
                    neg_αΔ = (-sf) * Δ - λΔ
                    if !isfinite(neg_αΔ)
                        return Inf
                    elseif neg_αΔ > 40.0
                        return exp(-sf * lo_eff + neg_αΔ - log(neg_αΔ) - log_den)
                    else
                        return exp(-sf * lo_eff + log(_phi_expm1(-neg_αΔ)) - log_den)
                    end
                elseif s_theta == -1.0
                    return exp(-sf * lo_eff - log_den)
                else
                    # -1 < sf * θ < 0 => αΔ = λΔ * (1 + sf * θ) > 0
                    log_1p = log1p(s_theta)
                    log_αΔ = log_λΔ + log_1p
                    if log_αΔ > 3.7
                        return exp(-sf * lo_eff - log_αΔ - log_den)
                    end
                    return exp(-sf * lo_eff + log(_phi_expm1(exp(log_αΔ))) - log_den)
                end
            end
        end
        return _dwell_laplace_generic(d, sf)
    else
        return _dwell_laplace_generic(d, sf)
    end
end

function _is_integer_discrete_dist(d::UnivariateDistribution)::Bool
    d isa DiscreteUnivariateDistribution || return false
    d isa Distributions.LocationScale && return false
    d isa Distributions.MixtureModel && return false
    d isa Distributions.Censored && return false
    d isa DiscreteNonParametric && return false
    if d isa Distributions.Truncated
        return _is_integer_discrete_dist(d.untruncated)
    end
    return true
end

function _dwell_laplace_generic(d::UnivariateDistribution, sf::Float64)::Float64
        # Exact summation for integer-lattice discrete distributions (including Truncated, Censored, and MixtureModel)
        if _is_integer_lattice_dist(d)
            lo_d = try Float64(Distributions.minimum(d)) catch; -Inf end
            hi_d = try Float64(Distributions.maximum(d)) catch; Inf end
            if isfinite(lo_d) && isinteger(lo_d) && (sf >= 0.0 || (isfinite(hi_d) && isinteger(hi_d) && (hi_d - lo_d) <= 10_000))
                k0 = Int(lo_d)
                max_steps = (isfinite(hi_d) && isinteger(hi_d)) ? min(100_000, Int(hi_d) - k0) : 100_000
                if !isfinite(hi_d) || Int(hi_d) - k0 <= 100_000
                    acc_d = 0.0
                    lc_prev = 0.0
                    converged = false
                    for step in 0:max_steps
                        k = k0 + step
                        kf = Float64(k)
                        lc_cur = (isfinite(hi_d) && kf >= hi_d) ? -Inf : _safe_logccdf(d, kf)
                        pk = if !isfinite(lc_prev)
                            0.0
                        elseif !isfinite(lc_cur)
                            exp(lc_prev)
                        elseif lc_cur < lc_prev
                            exp(lc_prev) * (-expm1(lc_cur - lc_prev))
                        else
                            0.0
                        end
                        if pk > 0.0
                            term = pk * exp(-sf * kf)
                            isfinite(term) || return Inf
                            acc_d += term
                        end
                        lc_prev = lc_cur
                        if !isfinite(lc_prev) || (sf >= 0.0 && step >= 16 && (lc_prev < -42.0 || (acc_d > 0.0 && exp(lc_prev - sf * kf) <= 1e-14 * acc_d)))
                            converged = true
                            break
                        end
                    end
                    if converged || (isfinite(hi_d) && k0 + max_steps >= hi_d)
                        return acc_d
                    end
                end
            end
        end
        # Check known MGF divergence for s < 0 (heavy-tailed distributions)
        if sf < 0.0 && ((d isa LogNormal && Float64(d.σ) > 0.0) || d isa Pareto || d isa Cauchy)
            return Inf
        end
        # Adaptive quadrature on bulk [0, 0.99] with scale-aware lower-tail breakpoints
        # plus log-survival tail [-log(0.01), t_max] extending adaptively for slowly converging negative s
        u_split = 0.99
        f_u(u::Float64) = begin
            val = exp(-sf * _safe_quantile(d, u))
            isfinite(val) ? val : Inf
        end
        u_bps = Float64[0.0, 1e-4, 0.05, u_split]
        if sf > 0.0
            for mult in (0.1, 1.0, 5.0, 20.0, 50.0)
                x_s = mult / sf
                if isfinite(x_s) && x_s > 0.0
                    u_s = _safe_cdf(d, x_s)
                    if isfinite(u_s) && u_s > 0.0 && u_s < u_split
                        push!(u_bps, u_s)
                    end
                end
            end
        end
        sort!(u_bps)
        acc = 0.0
        prev_u = u_bps[1]
        for k in 2:length(u_bps)
            cur_u = u_bps[k]
            cur_u > prev_u * (1.0 + 1e-13) || continue
            acc += _adapt_gl_quad(f_u, prev_u, cur_u; rtol = 1e-12, atol = 0.0, maxdepth = 12)
            prev_u = cur_u
        end
        if prev_u < u_split
            acc += _adapt_gl_quad(f_u, prev_u, u_split; rtol = 1e-12, atol = 0.0, maxdepth = 12)
        end
        isfinite(acc) || return Inf
        gl_x = (-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526)
        gl_w = ( 0.3478548451374538,  0.6521451548625461, 0.6521451548625461, 0.3478548451374538)
        # Tail integral via t = -log(1 - u) >= -log(0.01): ∫ exp(-s Q(1 - e^-t) - t) dt
        t_cur = -log(1.0 - u_split)
        dt_t = 1.5
        last_panel = 0.0
        prev_panel = Inf
        unbounded_neg = sf < 0.0 && !isfinite(try Float64(Distributions.maximum(d)) catch; Inf end)
        max_panels = sf < 0.0 ? 400 : 24
        for j in 1:max_panels
            a = t_cur
            b = t_cur + dt_t
            mid = 0.5 * (a + b)
            half = 0.5 * dt_t
            panel = 0.0
            for q in 1:4
                t = mid + half * gl_x[q]
                qv = t < 35.0 ? _safe_quantile(d, -expm1(-t); e = t) : _inv_logccdf_safe(d, -t)
                if !isfinite(qv) && t < 35.0
                    qv = _inv_logccdf_safe(d, -t)
                end
                val = if isinf(qv)
                    (sf > 0.0 && qv > 0.0) ? 0.0 : Inf
                else
                    exp(-sf * qv - t)
                end
                isfinite(val) || return Inf
                panel += half * gl_w[q] * val
            end
            isfinite(panel) || return Inf
            acc += panel
            last_panel = panel
            t_cur = b
            if j >= 24 && panel <= 1e-14 * max(1.0, acc)
                break
            end
            if unbounded_neg && j >= 24 && panel > prev_panel * 1.0001 && panel > 1e-12 * acc
                return Inf
            end
            prev_panel = panel
        end
        # Guard against unresolved / non-convergent upper tail when s < 0 on unbounded distributions
        if unbounded_neg && acc > 0.0 && last_panel > 1e-4 * acc
            return Inf
        end
        return acc
end

"""
    branching_extinction_prob(dwell_dist::UnivariateDistribution, β::Real) -> Float64

Exact early branching-process extinction probability `q ∈ (0, 1]` for a single initial
infective with transmission rate `β` and infectious period `τ ~ dwell_dist`, solving
the Laplace-transform fixed-point equation `q = L_τ(β (1 - q))`.
"""
function branching_extinction_prob(dwell_dist::UnivariateDistribution, β::Real)::Float64
    βf = Float64(β)
    (isfinite(βf) && βf >= 0.0) || throw(ArgumentError("β must be finite and >= 0."))
    m_d = _dist_mean_safe(dwell_dist)
    isfinite(m_d) || throw(DomainError(m_d, "branching_extinction_prob requires finite mean dwell; got $m_d."))
    R0 = βf * m_d
    R0 <= 1.0 && return 1.0
    # R25-M51: Closed-form for Exponential & cancellation-free survival-probability root p = 1 - q
    if dwell_dist isa Exponential
        return 1.0 / R0
    end
    var_d = try Float64(Distributions.var(dwell_dist)) catch; NaN end
    m2_d = isfinite(var_d) ? (var_d + m_d * m_d) : NaN
    @inline function _g_surv(p::Float64)::Float64
        s = βf * p
        if dwell_dist isa Dirac
            return (-expm1(-s * m_d)) / p - 1.0
        elseif dwell_dist isa Gamma || dwell_dist isa Erlang
            α_g = Float64(Distributions.shape(dwell_dist))
            θ_g = Float64(Distributions.scale(dwell_dist))
            return (-expm1(-α_g * log1p(s * θ_g))) / p - 1.0
        elseif isfinite(m2_d) && s * m_d < 1e-6 && (s * s * m2_d) < 1e-10
            return (R0 - 1.0) - 0.5 * (βf * βf * m2_d) * p
        end
        return (1.0 - dwell_laplace(dwell_dist, s)) / p - 1.0
    end
    p_lo = min(0.5, max(1e-15, 0.25 * (R0 - 1.0) / max(R0, 1.0)))
    while p_lo > 1e-300 && _g_surv(p_lo) <= 0.0
        p_lo *= 0.25
    end
    _g_surv(p_lo) <= 0.0 && return 1.0
    p_star = Roots.find_zero(_g_surv, (p_lo, 1.0), Roots.Brent(); xatol = 0.0, xrtol = 1e-14)
    if p_star >= 1.0 - 1e-12
        # R26-M15: Avoid 1 - p_star cancellation for tiny extinction probabilities via fixed-point identity q = L(β p*)
        return clamp(dwell_laplace(dwell_dist, βf * p_star), 0.0, 1.0)
    end
    return clamp(1.0 - p_star, 0.0, 1.0)
end

function _has_zero_mgf_radius(d::UnivariateDistribution)::Bool
    if (d isa LogNormal && Float64(d.σ) > 0.0) || d isa Pareto || d isa Cauchy
        return true
    elseif d isa Weibull
        return Float64(Distributions.shape(d)) < 1.0
    elseif d isa Distributions.Truncated
        return isinf(_bound_hi(d.upper)) && _has_zero_mgf_radius(d.untruncated)
    elseif d isa Distributions.Censored
        return isinf(_bound_hi(d.upper)) && _has_zero_mgf_radius(d.uncensored)
    elseif d isa Distributions.LocationScale
        return Float64(d.σ) > 0.0 && _has_zero_mgf_radius(d.ρ)
    elseif d isa Distributions.MixtureModel
        ps = Distributions.probs(d); cs = Distributions.components(d)
        return any(i -> Float64(ps[i]) > 0.0 && _has_zero_mgf_radius(cs[i]), eachindex(cs))
    end
    return false
end

"""
    euler_lotka_r(dwell_dist::UnivariateDistribution, R0::Real) -> Float64

Solve the exact Euler–Lotka equation for the exponential growth rate `r` given
constant infectivity over infectious period `τ ~ dwell_dist` and reproduction number `R0`:
generation-time Laplace transform `L_g(r) = (1 - L_τ(r)) / (r * E[τ])`, solving `R0 * L_g(r) = 1`.
"""
function euler_lotka_r(dwell_dist::UnivariateDistribution, R0::Real)::Float64
    r0 = Float64(R0)
    (isfinite(r0) && r0 > 0.0) || throw(ArgumentError("R0 must be finite and > 0."))
    μ = _dist_mean_safe(dwell_dist)
    (isfinite(μ) && μ > 0.0) || throw(DomainError(μ, "dwell_dist must have finite positive mean."))
    abs(r0 - 1.0) <= 1e-14 && return 0.0
    # Solve in dimensionless variable x = r * μ so brackets, thresholds, and tolerances
    # are completely invariant under rescaling time units.
    # Use cancellation-free closed forms and smooth small-x Taylor expansion near x = 0 (R0 ≈ 1).
    ig_log_cv2 = NaN
    cv2_opt = if dwell_dist isa InverseGaussian
        μ_ig, λ_ig = Float64.(Distributions.params(dwell_dist))
        ig_log_cv2 = log(μ_ig) - log(λ_ig)
        exp(ig_log_cv2)
    else
        try
            v = Float64(Distributions.var(dwell_dist))
            isfinite(v) ? (v / (μ * μ)) : NaN
        catch
            NaN
        end
    end
    @inline function Lg_x(x::Float64)::Float64
        x == 0.0 && return 1.0
        if dwell_dist isa Exponential
            (1.0 + x) > 0.0 || return Inf
            return 1.0 / (1.0 + x)
        elseif dwell_dist isa Dirac
            return -expm1(-x) / x
        elseif dwell_dist isa Gamma || dwell_dist isa Erlang
            α = Float64(Distributions.shape(dwell_dist))
            (1.0 + x / α) > 0.0 || return Inf
            return -expm1(-α * log1p(x / α)) / x
        elseif dwell_dist isa InverseGaussian
            if x > 0.0
                log_u = log(2.0) + ig_log_cv2 + log(x)
                log_r = 0.5 * (log_u > 0.0 ? (log_u + log1p(exp(-log_u))) : log1p(exp(log_u)))
                log_1pr = log_r + log1p(exp(-log_r))
                arg = exp(log(2.0) + log(x) - log_1pr)
                return -expm1(-arg) / x
            else
                u = 2.0 * cv2_opt * x
                (1.0 + u) >= 0.0 || return Inf
                return -expm1(-2.0 * x / (1.0 + sqrt(1.0 + u))) / x
            end
        elseif isfinite(cv2_opt) && abs(x) * (1.0 + cv2_opt) < 1e-6 &&
               (x > 0.0 || isfinite(dwell_laplace(dwell_dist, x / μ)))
            return 1.0 - 0.5 * (1.0 + cv2_opt) * x
        end
        return (1.0 - dwell_laplace(dwell_dist, x / μ)) / x
    end
    fx(x) = r0 * Lg_x(x) - 1.0
    if r0 > 1.0
        hi = (r0 - 1.0) * 2.0 + 1.0
        while fx(hi) > 0.0 && hi < 1e12
            hi *= 2.0
        end
        return Roots.find_zero(fx, (0.0, hi), Roots.Brent()) / μ
    else
        # R25-H15: Reject distributions with zero negative-MGF radius (e.g. LogNormal, Pareto, Weibull(α < 1))
        if _has_zero_mgf_radius(dwell_dist)
            throw(DomainError(r0, "Euler–Lotka equation has no real root in the MGF domain of `dwell_dist` for R0=$r0."))
        end
        # x < 0; lower bound limited by MGF domain of dwell_dist
        lo = -0.5
        while lo > -1e10
            val = try
                fx(lo)
            catch
                NaN
            end
            if isfinite(val) && val > 0.0
                r_sol = Roots.find_zero(fx, (lo, 0.0), Roots.Brent()) / μ
                isfinite(dwell_laplace(dwell_dist, r_sol)) ||
                    throw(DomainError(r0, "Euler–Lotka equation has no real root in the MGF domain of `dwell_dist` for R0=$r0."))
                return r_sol
            end
            if !isfinite(val)
                # Shrink back into finite domain
                lo_ok = 0.0
                for _ in 1:60
                    mid = 0.5 * (lo + lo_ok)
                    vm = try
                        fx(mid)
                    catch
                        NaN
                    end
                    if isfinite(vm)
                        lo_ok = mid
                        if vm > 0.0
                            r_sol = Roots.find_zero(fx, (lo_ok, 0.0), Roots.Brent()) / μ
                            isfinite(dwell_laplace(dwell_dist, r_sol)) ||
                                throw(DomainError(r0, "Euler–Lotka equation has no real root in the MGF domain of `dwell_dist` for R0=$r0."))
                            return r_sol
                        end
                    else
                        lo = mid
                    end
                end
                throw(DomainError(r0, "Euler–Lotka equation has no real root in the MGF domain of `dwell_dist` for R0=$r0."))
            end
            lo *= 2.0
        end
        throw(DomainError(r0, "Failed to bracket negative Euler–Lotka root for R0=$r0."))
    end
end

# ---------------------------------------------------------------------------
# Bernstein Complete-Monotonicity Diagnostic: Frailty vs. Multi-Hit
# ---------------------------------------------------------------------------

"""
    diagnose_frailty_vs_multihit(H_grid::AbstractVector{<:Real},
                                 S_grid::AbstractVector{<:Real};
                                 tol = 1e-3)

Non-parametric Bernstein-theorem diagnostic testing whether an observed `(H, S(H))`
curve is consistent with static susceptibility frailty (completely monotone `S(H) = L_A(H)`,
so empirical `h_eff(H) = -d/dH log S(H)` is non-increasing) versus multi-hit / cooperative
infection thresholds (increasing `h_eff(H)`).

Returns `(classification, H_mid, h_eff, slope, frac_increasing)` where `classification`
is `:frailty_consistent`, `:homogeneous`, `:multihit_violation`, or `:nonmonotone`.
"""
function diagnose_frailty_vs_multihit(H_grid::AbstractVector{<:Real},
                                      S_grid::AbstractVector{<:Real};
                                      tol::Real = 1e-3)
    length(H_grid) == length(S_grid) && length(H_grid) >= 3 ||
        throw(ArgumentError("H_grid and S_grid must have equal length >= 3."))
    Hs = Float64.(H_grid)
    Ss = Float64.(S_grid)
    issorted(Hs) || throw(ArgumentError("H_grid must be sorted ascending."))
    all(>(0.0), Ss) || throw(ArgumentError("S_grid must be strictly positive."))

    H_mid = Float64[]
    heff = Float64[]
    for i in 1:(length(Hs) - 1)
        dH = Hs[i + 1] - Hs[i]
        dH > 0.0 || continue
        push!(H_mid, 0.5 * (Hs[i] + Hs[i + 1]))
        push!(heff, -(log(Ss[i + 1]) - log(Ss[i])) / dH)
    end
    length(heff) >= 2 || throw(ArgumentError("Need at least two strictly increasing H intervals."))

    # OLS slope of h_eff vs H_mid
    hm = sum(H_mid) / length(H_mid)
    ym = sum(heff) / length(heff)
    num = sum((H_mid[i] - hm) * (heff[i] - ym) for i in eachindex(heff))
    den = sum((H_mid[i] - hm)^2 for i in eachindex(heff))
    slope = den > 0.0 ? num / den : 0.0

    y_scale = maximum(abs, heff)
    H_span = H_mid[end] - H_mid[1]
    scale_h = max(y_scale, floatmin(Float64)) / max(H_span, 1e-12 * max(abs(H_mid[end]), abs(H_mid[1]), floatmin(Float64)))
    slope_tol = Float64(tol) * scale_h
    n_inc = 0
    n_dec = 0
    n_seg = length(heff) - 1
    @inbounds for i in 1:n_seg
        dH_m = H_mid[i + 1] - H_mid[i]
        loc_slope = dH_m > 0.0 ? ((heff[i + 1] - heff[i]) / dH_m) : 0.0
        if loc_slope > slope_tol
            n_inc += 1
        elseif loc_slope < -slope_tol
            n_dec += 1
        end
    end
    frac_inc = n_inc / n_seg
    frac_dec = n_dec / n_seg

    cls = if frac_inc >= 0.25 && frac_dec >= 0.25
        :nonmonotone
    elseif slope > slope_tol && (frac_inc > 0.5 || (n_inc > 0 && n_dec == 0))
        :multihit_violation
    elseif slope < -slope_tol && (frac_dec > 0.5 || (n_dec > 0 && n_inc == 0))
        :frailty_consistent
    elseif n_inc > 0 && n_dec > 0
        :nonmonotone
    else
        :homogeneous
    end
    return (classification = cls, H_mid = H_mid, h_eff = heff,
            slope = slope, frac_increasing = frac_inc)
end
