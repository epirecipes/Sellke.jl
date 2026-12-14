# ===========================================================================
# Non-Centered Sellke Bayesian Inference (NCP-ESS & Tempered NCP-SMC)
# (Neal & Roberts 2005; Murray, Adams & MacKay 2010; Xiang & Neal 2016)
# ===========================================================================
#
# Reparameterizes a Sellke epidemic trajectory via a standard Gaussian latent
# vector z ~ N(0, I_D) mapped through the exact probability integral transform
# U_d = Φ(z_d) = 0.5 * erfc(-z_d / sqrt(2)) inside `GaussianSellkeNoise`.
# Every Sellke solver becomes a deterministic map (θ, z) ↦ X(t; θ, z), unlocking:
#   1. `ncp_elliptical_slice` — tuning-free Murray–Adams–MacKay Elliptical Slice
#      Sampling on latent trajectories z coupled with adaptive non-centered
#      parameter updates on θ.
#   2. `ncp_smc` — adaptively tempered Sequential Monte Carlo over (θ, z) with
#      unbiased log marginal likelihood (evidence) for Bayesian model comparison.

"""
    GaussianSellkeNoise(z::Vector{Float64}, n_thresh::Int, n_dwell::Int;
                        fallback::SellkeNoise = SellkeNoise(1, 1))

Non-centered Gaussian Sellke noise tape (`<: AbstractSellkeNoise`) mapping a latent
vector `z ~ N(0, I_D)` directly into open-interval uniforms `U_d = Φ(z_d) ∈ (0, 1)`:
- Threshold draws (`LANE_Q_ORD`, `LANE_Q_IND`) read coordinates `1:n_thresh`.
- Autonomous dwell draws (`LANE_DWELL`) read coordinates `(n_thresh + 1):(n_thresh + n_dwell)`.
- Secondary lanes (`LANE_BRANCH`, `LANE_HET_SUS`, `LANE_HET_INF`, etc.) read any
  remaining coordinates `(n_thresh + n_dwell + 1):length(z)` or fall back cleanly to
  `fallback::SellkeNoise`.
"""
struct GaussianSellkeNoise <: AbstractSellkeNoise
    z::Vector{Float64}
    n_thresh::Int
    n_dwell::Int
    fallback::SellkeNoise
    function GaussianSellkeNoise(z::AbstractVector{<:Real}, n_thresh::Integer, n_dwell::Integer;
                                 fallback::SellkeNoise = SellkeNoise(1, 1))
        nt = Int(n_thresh)
        nd = Int(n_dwell)
        (nt >= 0 && nd >= 0) || throw(ArgumentError("n_thresh and n_dwell must be >= 0."))
        zv = Float64.(collect(z))
        return new(zv, nt, nd, fallback)
    end
end

"""
    gaussian_noise_dim(prob::SellkeProblem; extra::Integer = 0) -> NamedTuple

Recommend `(n_thresh, n_dwell, total_dim)` for [`GaussianSellkeNoise`](@ref) sized
to cover all primary threshold and autonomous dwell draws of `prob`.
"""
function gaussian_noise_dim(prob::SellkeProblem; extra::Integer = 0)
    sc = prob.report.structural
    auto_specs = compile_autonomous_exits(prob.report)
    n_sus = isempty(sc.driven) ? sum(prob.u0) : sum(prob.u0[s] for s in sc.driven)
    n_stages = max(1, count(a -> haskey(auto_specs, a) && !isempty(auto_specs[a].dists), sc.autonomous))
    n_tot = sum(prob.u0)
    nt = max(1, n_sus)
    nd = max(1, n_stages * n_tot)
    ex = max(0, Int(extra))
    return (n_thresh = nt, n_dwell = nd, total_dim = nt + nd + ex)
end

next_replicate(noise::GaussianSellkeNoise, rep::Integer) =
    GaussianSellkeNoise(noise.z, noise.n_thresh, noise.n_dwell;
                        fallback = next_replicate(noise.fallback, rep))

@inline _noise_seed(noise::GaussianSellkeNoise)::UInt64 = noise.fallback.seed
@inline _noise_replicate(noise::GaussianSellkeNoise)::UInt64 = noise.fallback.replicate

@inline function _std_norm_cdf(z::Float64)::Float64
    u = 0.5 * SpecialFunctions.erfc(-z * 0.7071067811865475)  # 1 / sqrt(2)
    return clamp(u, 2.220446049250313e-16, 1.0 - 2.220446049250313e-16)
end

@inline function _gaussian_coord(noise::GaussianSellkeNoise, lane::UInt64,
                                 entity_id::Integer, sub_id::Integer, step::Integer)::Int
    D = length(noise.z)
    D == 0 && return 0
    lo = Int(UInt64(entity_id) & 0x0000_ffff_ffff_ffff)
    s = Int(step)
    sub = Int(sub_id)
    if lane == LANE_Q_ORD
        idx = (sub == 0 && lo <= 1) ? s : (s + 31 * sub + 97 * lo)
        return (1 <= idx <= min(noise.n_thresh, D)) ? idx : 0
    elseif lane == LANE_Q_IND
        k = (s > 1 && lo <= 1) ? s : (lo >= 1 ? lo : s)
        return (1 <= k <= min(noise.n_thresh, D)) ? k : 0
    elseif lane == LANE_DWELL
        k = (lo >= 1 ? lo : s) + noise.n_thresh * sub + (s > 1 ? (s - 1) * max(1, noise.n_thresh) : 0)
        if 1 <= k <= noise.n_dwell
            pos = noise.n_thresh + k
            return pos <= D ? pos : 0
        end
        return 0
    else
        base = noise.n_thresh + noise.n_dwell
        rem = D - base
        rem <= 0 && return 0
        h = (UInt64(lane) * 0x9e3779b97f4a7c15) ⊻ (UInt64(entity_id) * 0xbf58476d1ce4e5b9) ⊻
            (UInt64(sub_id) * 0x94d049bb133111eb) ⊻ UInt64(step)
        return base + Int(h % UInt64(rem)) + 1
    end
end

@inline function philox_word(noise::GaussianSellkeNoise, lane::UInt64,
                             entity_id::UInt64, sub_id::UInt64, step::Integer)::UInt64
    return philox_word(noise.fallback, lane, entity_id, sub_id, step)
end

@inline function draw_uniform(noise::GaussianSellkeNoise, lane::UInt64,
                              entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    idx = _gaussian_coord(noise, lane, entity_id, sub_id, step)
    if idx > 0
        return _std_norm_cdf(@inbounds noise.z[idx])
    end
    return draw_uniform(noise.fallback, lane, entity_id, sub_id, step)
end

# ---------------------------------------------------------------------------
# Result Container & Diagnostics
# ---------------------------------------------------------------------------

"""
    NCPInferenceResult

Posterior output of [`ncp_elliptical_slice`](@ref) or [`ncp_smc`](@ref):
- `param_names`: inferred parameter symbols
- `samples`: `(n_samples × n_params)` matrix of posterior draws
- `logliks`, `logpriors`: log-likelihood and log-prior at each stored draw
- `param_means`, `param_sds`, `param_ci95`: posterior summaries per parameter
- `ess_per_param`: effective sample size per parameter (autocorrelation-adjusted for MCMC,
  importance ESS for SMC)
- `accept_rate`: parameter-proposal acceptance rate
- `mean_ess_evals`: average likelihood evaluations per Elliptical Slice Sampling step
- `method`: `:ncp_ess` or `:ncp_smc`
- `log_evidence`: unbiased log marginal likelihood (`NaN` for `:ncp_ess`, finite for `:ncp_smc`)
- `temperatures`: adaptive tempering schedule (`Float64[]` for `:ncp_ess`)
"""
struct NCPInferenceResult
    param_names::Vector{Symbol}
    samples::Matrix{Float64}
    logliks::Vector{Float64}
    logpriors::Vector{Float64}
    param_means::Dict{Symbol, Float64}
    param_sds::Dict{Symbol, Float64}
    param_ci95::Dict{Symbol, Tuple{Float64, Float64}}
    ess_per_param::Dict{Symbol, Float64}
    accept_rate::Float64
    mean_ess_evals::Float64
    method::Symbol
    log_evidence::Float64
    temperatures::Vector{Float64}
end

function Base.show(io::IO, r::NCPInferenceResult)
    ev_str = isfinite(r.log_evidence) ? ", logZ=$(round(r.log_evidence; digits=3))" : ""
    println(io, "NCPInferenceResult (method=:$(r.method), draws=$(size(r.samples, 1)), accept=$(round(100*r.accept_rate; digits=1))%$ev_str)")
    for p in r.param_names
        ci = r.param_ci95[p]
        println(io, "  $(rpad(string(p), 10)): mean = $(round(r.param_means[p]; digits=4)) ± $(round(r.param_sds[p]; digits=4)),  95% CI = [$(round(ci[1]; digits=4)), $(round(ci[2]; digits=4))],  ESS = $(round(r.ess_per_param[p]; digits=1))")
    end
end

# Geyer initial-positive-sequence autocorrelation ESS
function _mcmc_ess(x::AbstractVector{Float64})::Float64
    n = length(x)
    n < 4 && return Float64(n)
    m = sum(x) / n
    v = sum((xi - m)^2 for xi in x) / n
    v <= 0.0 && return Float64(n)
    max_lag = min(n ÷ 2, 100)
    rho_sum = 0.0
    for k in 1:max_lag
        acc = 0.0
        @inbounds for i in 1:(n - k)
            acc += (x[i] - m) * (x[i + k] - m)
        end
        rk = (acc / n) / v
        rk <= 0.0 && break
        rho_sum += rk
    end
    return clamp(n / (1.0 + 2.0 * rho_sum), 1.0, Float64(n))
end

function _summarize_ncp(param_names::Vector{Symbol}, samples::Matrix{Float64},
                        logliks::Vector{Float64}, logpriors::Vector{Float64},
                        accept_rate::Float64, mean_ess_evals::Float64,
                        method::Symbol, log_evidence::Float64,
                        temperatures::Vector{Float64},
                        ess_override::Union{Nothing, Float64} = nothing)::NCPInferenceResult
    ns, np = size(samples)
    means = Dict{Symbol, Float64}()
    sds = Dict{Symbol, Float64}()
    cis = Dict{Symbol, Tuple{Float64, Float64}}()
    ess_d = Dict{Symbol, Float64}()
    lo_i = max(1, round(Int, 0.025 * ns))
    hi_i = min(ns, round(Int, 0.975 * ns))
    for j in 1:np
        col = vec(samples[:, j])
        μ = sum(col) / ns
        sd = ns > 1 ? sqrt(sum((c - μ)^2 for c in col) / (ns - 1)) : 0.0
        sc = sort(col)
        p = param_names[j]
        means[p] = μ
        sds[p] = sd
        cis[p] = (sc[lo_i], sc[hi_i])
        ess_d[p] = ess_override === nothing ? _mcmc_ess(col) : ess_override
    end
    return NCPInferenceResult(param_names, samples, logliks, logpriors,
                              means, sds, cis, ess_d, accept_rate, mean_ess_evals,
                              method, log_evidence, temperatures)
end

# ---------------------------------------------------------------------------
# Unconstrained Parameter Bijections (Respecting Prior Support Automatically)
# ---------------------------------------------------------------------------

struct _PriorBijection
    lo::Float64
    hi::Float64
end

function _make_bijection(d::UnivariateDistribution)::_PriorBijection
    return _PriorBijection(Float64(Distributions.minimum(d)), Float64(Distributions.maximum(d)))
end

@inline function _to_unconstrained(b::_PriorBijection, x::Float64)::Float64
    if isfinite(b.lo) && isfinite(b.hi)
        u = clamp((x - b.lo) / (b.hi - b.lo), 1e-12, 1.0 - 1e-12)
        return log(u / (1.0 - u))
    elseif isfinite(b.lo)
        return log(max(1e-12, x - b.lo))
    elseif isfinite(b.hi)
        return log(max(1e-12, b.hi - x))
    else
        return x
    end
end

@inline function _from_unconstrained(b::_PriorBijection, η::Float64)::Tuple{Float64, Float64}
    # Returns (x, log|dx/dη|)
    if isfinite(b.lo) && isfinite(b.hi)
        # Stable sigmoid
        s = η >= 0.0 ? 1.0 / (1.0 + exp(-η)) : (e = exp(η); e / (1.0 + e))
        log_jac = log(b.hi - b.lo) + (η >= 0.0 ? (-η - 2.0 * log1p(exp(-η))) : (η - 2.0 * log1p(exp(η))))
        return (b.lo + (b.hi - b.lo) * s, log_jac)
    elseif isfinite(b.lo)
        e = exp(clamp(η, -50.0, 50.0))
        return (b.lo + e, clamp(η, -50.0, 50.0))
    elseif isfinite(b.hi)
        e = exp(clamp(η, -50.0, 50.0))
        return (b.hi - e, clamp(η, -50.0, 50.0))
    else
        return (η, 0.0)
    end
end

# Single Elliptical Slice Sampling (Murray, Adams & MacKay 2010) move on z ~ N(0, I)
function _ess_step!(z::Vector{Float64}, cur_ll::Float64, eval_ll_z::Function,
                    rng::AbstractRNG; max_shrink::Int = 60)::Tuple{Float64, Int}
    D = length(z)
    ν = randn(rng, D)
    logy = cur_ll + log(rand(rng))
    α = 2.0 * π * rand(rng)
    α_min = α - 2.0 * π
    α_max = α
    z_prop = Vector{Float64}(undef, D)
    evals = 0
    for _ in 1:max_shrink
        ca = cos(α); sa = sin(α)
        @inbounds for d in 1:D
            z_prop[d] = z[d] * ca + ν[d] * sa
        end
        ll_prop = Float64(eval_ll_z(z_prop))
        evals += 1
        if isfinite(ll_prop) && ll_prop > logy
            copyto!(z, z_prop)
            return (ll_prop, evals)
        end
        if α < 0.0
            α_min = α
        else
            α_max = α
        end
        α = α_min + rand(rng) * (α_max - α_min)
        if abs(α_max - α_min) < 1e-12
            return (cur_ll, evals)
        end
    end
    return (cur_ll, evals)
end

# Build observation log-likelihood evaluator from either AbstractObservationModel or custom fn
function _make_obs_ll_fn(obs_model::AbstractObservationModel, y_obs::AbstractVector{<:Real},
                         obs_times::AbstractVector{<:Real};
                         species = nothing, mode::Symbol = :incidence)
    ts = Float64.(collect(obs_times))
    ys = Float64.(collect(y_obs))
    return function (sol::SellkeSolution)
        ll = observation_loglikelihood(obs_model, sol, ys; times = ts, species = species, mode = mode)
        return isfinite(ll) ? Float64(ll) : -Inf
    end
end

# ---------------------------------------------------------------------------
# 1. Non-Centered Sellke Elliptical Slice Sampling (ncp_elliptical_slice)
# ---------------------------------------------------------------------------

"""
    ncp_elliptical_slice(prob::SellkeProblem, priors, loglik_fn;
                         alg = SellkeAuto(), n_samples = 400, burnin = 150,
                         thin = 1, proposal_scale = 0.25, latent_dim = :auto,
                         seed = 1, init_params = nothing, kwargs...) -> NCPInferenceResult

    ncp_elliptical_slice(prob::SellkeProblem, priors,
                         obs_model::AbstractObservationModel,
                         y_obs::AbstractVector{<:Real},
                         obs_times::AbstractVector{<:Real};
                         species = nothing, mode = :incidence, kwargs...) -> NCPInferenceResult

Bayesian inference for partially observed (and possibly non-Markovian) stochastic
epidemics using **Non-Centered Sellke Elliptical Slice Sampling (NCP-ESS)**:
1. Updates all latent thresholds and dwell times jointly via tuning-free
   Murray–Adams–MacKay (2010) Elliptical Slice Sampling in Gaussian Sellke coordinates `z`.
2. Updates model parameters `θ` via adaptive random-walk Metropolis on unconstrained
   prior-bijected coordinates while holding `z` **fixed** (exploiting Sellke coupling so
   proposals move smoothly without centered DA-MCMC degeneracy).
"""
function ncp_elliptical_slice(prob::SellkeProblem,
                              priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                              loglik_fn::Function;
                              alg = SellkeAuto(),
                              n_samples::Integer = 400,
                              burnin::Integer = 150,
                              thin::Integer = 1,
                              proposal_scale::Real = 0.25,
                              latent_dim = :auto,
                              seed::Integer = 1,
                              init_params = nothing,
                              kwargs...)::NCPInferenceResult
    ns = Int(n_samples)
    nb = Int(burnin)
    th = max(1, Int(thin))
    np = length(priors)
    (ns >= 4 && nb >= 0 && np >= 1) ||
        throw(ArgumentError("ncp_elliptical_slice requires n_samples >= 4, burnin >= 0, and >= 1 prior."))

    p_names = Symbol[first(pr) for pr in priors]
    p_dists = UnivariateDistribution[last(pr) for pr in priors]
    bijs = [_make_bijection(d) for d in p_dists]
    resolved_alg = _select_coupled_alg(prob, alg)
    rng = Random.Xoshiro(UInt64(seed) ⊻ 0x9e3779b97f4a7c15)

    dims = if latent_dim === :auto
        gaussian_noise_dim(prob)
    elseif latent_dim isa NamedTuple
        latent_dim
    else
        d_int = Int(latent_dim)
        (n_thresh = d_int ÷ 2, n_dwell = d_int - d_int ÷ 2, total_dim = d_int)
    end
    D = dims.total_dim
    fb_noise = SellkeNoise(seed, 1)

    p_pairs = Vector{Pair{Symbol, Float64}}(undef, np)
    @inline function eval_ll(θ::Vector{Float64}, z::Vector{Float64})::Float64
        for j in 1:np
            p_pairs[j] = p_names[j] => θ[j]
        end
        pr = SciMLBase.remake(prob; p = p_pairs)
        gn = GaussianSellkeNoise(z, dims.n_thresh, dims.n_dwell; fallback = fb_noise)
        sol = SciMLBase.solve(pr, resolved_alg; noise = gn, kwargs...)
        ll = Float64(loglik_fn(sol))
        return isfinite(ll) ? ll : -Inf
    end

    @inline function eval_logprior_and_jac(η::Vector{Float64})::Tuple{Vector{Float64}, Float64, Float64}
        θ = Vector{Float64}(undef, np)
        lp = 0.0
        lj = 0.0
        for j in 1:np
            xj, jval = _from_unconstrained(bijs[j], η[j])
            θ[j] = xj
            lp += Float64(Distributions.logpdf(p_dists[j], xj))
            lj += jval
        end
        return (θ, lp, lj)
    end

    # Initialize (θ, z) at a finite-likelihood point (draw from prior if needed)
    θ_cur = if init_params !== nothing
        Float64[Float64(init_params[j]) for j in 1:np]
    else
        Float64[Float64(Distributions.mean(p_dists[j])) for j in 1:np]
    end
    η_cur = Float64[_to_unconstrained(bijs[j], θ_cur[j]) for j in 1:np]
    z_cur = randn(rng, D)
    θ_cur, lp_cur, lj_cur = eval_logprior_and_jac(η_cur)
    ll_cur = eval_ll(θ_cur, z_cur)
    for _ in 1:500
        isfinite(ll_cur) && isfinite(lp_cur) && break
        for j in 1:np
            θ_cur[j] = Float64(rand(rng, p_dists[j]))
            η_cur[j] = _to_unconstrained(bijs[j], θ_cur[j])
        end
        z_cur = randn(rng, D)
        θ_cur, lp_cur, lj_cur = eval_logprior_and_jac(η_cur)
        ll_cur = eval_ll(θ_cur, z_cur)
    end
    isfinite(ll_cur) ||
        throw(ErrorException("ncp_elliptical_slice could not find an initial (θ, z) with finite log-likelihood."))

    total_iters = nb + ns * th
    samples = Matrix{Float64}(undef, ns, np)
    logliks = Vector{Float64}(undef, ns)
    logpriors = Vector{Float64}(undef, ns)

    step_scales = fill(Float64(proposal_scale), np)
    n_acc = 0
    n_prop = 0
    tot_ess_evals = 0
    store_idx = 0

    for it in 1:total_iters
        # 1. Latent Sellke trajectory update via Elliptical Slice Sampling (fixed θ_cur)
        ll_cur, ev_cnt = _ess_step!(z_cur, ll_cur, zp -> eval_ll(θ_cur, zp), rng)
        tot_ess_evals += ev_cnt

        # 2. Non-centered parameter update (fixed z_cur!)
        η_prop = copy(η_cur)
        for j in 1:np
            η_prop[j] += step_scales[j] * randn(rng)
        end
        θ_prop, lp_prop, lj_prop = eval_logprior_and_jac(η_prop)
        n_prop += 1
        accepted = false
        if isfinite(lp_prop)
            ll_prop = eval_ll(θ_prop, z_cur)
            log_α = (ll_prop + lp_prop + lj_prop) - (ll_cur + lp_cur + lj_cur)
            if isfinite(log_α) && log(rand(rng)) < log_α
                η_cur = η_prop
                θ_cur = θ_prop
                lp_cur = lp_prop
                lj_cur = lj_prop
                ll_cur = ll_prop
                n_acc += 1
                accepted = true
            end
        end

        # Robbins–Monro step-size adaptation during burn-in (targeting ~0.30 acceptance)
        if it <= nb
            γ_ad = 0.05 / (1.0 + 0.05 * it)^0.6
            factor = exp(γ_ad * ((accepted ? 1.0 : 0.0) - 0.30))
            for j in 1:np
                step_scales[j] = clamp(step_scales[j] * factor, 1e-3, 5.0)
            end
        elseif (it - nb) % th == 0
            store_idx += 1
            for j in 1:np
                samples[store_idx, j] = θ_cur[j]
            end
            logliks[store_idx] = ll_cur
            logpriors[store_idx] = lp_cur
        end
    end

    return _summarize_ncp(p_names, samples, logliks, logpriors,
                          n_acc / max(1, n_prop), tot_ess_evals / max(1, total_iters),
                          :ncp_ess, NaN, Float64[])
end

function ncp_elliptical_slice(prob::SellkeProblem,
                              priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                              obs_model::AbstractObservationModel,
                              y_obs::AbstractVector{<:Real},
                              obs_times::AbstractVector{<:Real};
                              species = nothing,
                              mode::Symbol = :incidence,
                              kwargs...)::NCPInferenceResult
    ll_fn = _make_obs_ll_fn(obs_model, y_obs, obs_times; species = species, mode = mode)
    return ncp_elliptical_slice(prob, priors, ll_fn; kwargs...)
end

function _resolve_obs_times(prob::SellkeProblem, obs_model::AbstractObservationModel,
                            obs_data::NamedTuple, y_vec, mode::Symbol)
    ts = Float64.(collect(obs_data.times))
    if !(obs_model isa PrevalenceSurvey) && mode === :incidence && length(ts) == length(y_vec)
        # observe(...; mode = :incidence) stores right bin edges; reconstruct left edge
        t_left = if length(ts) >= 2
            max(prob.tspan[1], 2.0 * ts[1] - ts[2])
        else
            prob.tspan[1]
        end
        return vcat(Float64[t_left], ts)
    end
    return ts
end

function ncp_elliptical_slice(prob::SellkeProblem,
                              priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                              obs_model::AbstractObservationModel,
                              obs_data::NamedTuple;
                              species = nothing,
                              mode::Symbol = :incidence,
                              kwargs...)::NCPInferenceResult
    y_vec = hasproperty(obs_data, :counts) ? obs_data.counts :
            hasproperty(obs_data, :y) ? obs_data.y :
            throw(ArgumentError("obs_data NamedTuple must have a `:counts` (or `:y`) field."))
    ts = _resolve_obs_times(prob, obs_model, obs_data, y_vec, mode)
    return ncp_elliptical_slice(prob, priors, obs_model, y_vec, ts;
                                species = species, mode = mode, kwargs...)
end

# ---------------------------------------------------------------------------
# 2. Adaptively Tempered Non-Centered Sellke SMC (ncp_smc)
# ---------------------------------------------------------------------------

"""
    ncp_smc(prob::SellkeProblem, priors, loglik_fn;
            alg = SellkeAuto(), n_particles = 128, ess_target = 0.5,
            n_rejuv = 2, latent_dim = :auto, seed = 1, kwargs...) -> NCPInferenceResult

    ncp_smc(prob::SellkeProblem, priors,
            obs_model::AbstractObservationModel,
            y_obs::AbstractVector{<:Real},
            obs_times::AbstractVector{<:Real};
            species = nothing, mode = :incidence, kwargs...) -> NCPInferenceResult

Adaptively tempered Sequential Monte Carlo over non-centered Sellke coordinates `(θ, z)`:
- Anneals `p_γ(θ, z) ∝ p(θ) N(z; 0, I_D) L(y | X(θ, z))^γ` from `γ = 0` (exact prior)
  to `γ = 1` (exact posterior), choosing each step `Δγ` by bisection to maintain
  `ESS >= ess_target * n_particles`.
- Rejuvenates particles after systematic resampling via tempered Elliptical Slice
  Sampling (`z`) + empirical-covariance non-centered Metropolis (`θ`).
- Returns an **unbiased estimate of the log marginal likelihood `log_evidence`** for
  Bayesian model comparison (e.g., Markovian vs. non-Markovian sojourn distributions).
"""
function ncp_smc(prob::SellkeProblem,
                 priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                 loglik_fn::Function;
                 alg = SellkeAuto(),
                 n_particles::Integer = 128,
                 ess_target::Real = 0.5,
                 n_rejuv::Integer = 2,
                 latent_dim = :auto,
                 seed::Integer = 1,
                 max_temps::Integer = 60,
                 kwargs...)::NCPInferenceResult
    P = Int(n_particles)
    np = length(priors)
    (P >= 16 && np >= 1 && 0.1 <= Float64(ess_target) <= 0.95) ||
        throw(ArgumentError("ncp_smc requires n_particles >= 16, >= 1 prior, and ess_target ∈ [0.1, 0.95]."))

    p_names = Symbol[first(pr) for pr in priors]
    p_dists = UnivariateDistribution[last(pr) for pr in priors]
    bijs = [_make_bijection(d) for d in p_dists]
    resolved_alg = _select_coupled_alg(prob, alg)
    rng = Random.Xoshiro(UInt64(seed) ⊻ 0xbf58476d1ce4e5b9)

    dims = if latent_dim === :auto
        gaussian_noise_dim(prob)
    elseif latent_dim isa NamedTuple
        latent_dim
    else
        d_int = Int(latent_dim)
        (n_thresh = d_int ÷ 2, n_dwell = d_int - d_int ÷ 2, total_dim = d_int)
    end
    D = dims.total_dim
    fb_noise = SellkeNoise(seed, 1)

    p_pairs = Vector{Pair{Symbol, Float64}}(undef, np)
    @inline function eval_ll(θ::Vector{Float64}, z::Vector{Float64})::Float64
        for j in 1:np
            p_pairs[j] = p_names[j] => θ[j]
        end
        pr = SciMLBase.remake(prob; p = p_pairs)
        gn = GaussianSellkeNoise(z, dims.n_thresh, dims.n_dwell; fallback = fb_noise)
        sol = SciMLBase.solve(pr, resolved_alg; noise = gn, kwargs...)
        ll = Float64(loglik_fn(sol))
        return isfinite(ll) ? ll : -Inf
    end

    @inline function eval_lp_jac(η::Vector{Float64})::Tuple{Vector{Float64}, Float64, Float64}
        θ = Vector{Float64}(undef, np)
        lp = 0.0
        lj = 0.0
        for j in 1:np
            xj, jval = _from_unconstrained(bijs[j], η[j])
            θ[j] = xj
            lp += Float64(Distributions.logpdf(p_dists[j], xj))
            lj += jval
        end
        return (θ, lp, lj)
    end

    # Initialize particles from exact prior p(θ) * N(z; 0, I_D)
    θs = [Float64[Float64(rand(rng, p_dists[j])) for j in 1:np] for _ in 1:P]
    ηs = [Float64[_to_unconstrained(bijs[j], θs[p][j]) for j in 1:np] for p in 1:P]
    zs = [randn(rng, D) for _ in 1:P]
    lps = Vector{Float64}(undef, P)
    ljs = Vector{Float64}(undef, P)
    lls = Vector{Float64}(undef, P)
    for p in 1:P
        θs[p], lps[p], ljs[p] = eval_lp_jac(ηs[p])
        lls[p] = eval_ll(θs[p], zs[p])
    end

    log_w = fill(-log(Float64(P)), P)
    γ_cur = 0.0
    log_Z = 0.0
    temps = Float64[0.0]
    ess_goal = Float64(ess_target) * P
    n_acc = 0
    n_prop = 0
    tot_ess_evals = 0
    tot_ess_steps = 0

    function _weights_and_ess(lw_base::Vector{Float64}, dγ::Float64)
        lw_new = Vector{Float64}(undef, P)
        lmax = -Inf
        @inbounds for p in 1:P
            v = lw_base[p] + (dγ == 0.0 ? 0.0 : dγ * lls[p])
            lw_new[p] = v
            if v > lmax
                lmax = v
            end
        end
        isfinite(lmax) || return (lw_new, -Inf, 0.0)
        s1 = 0.0
        s2 = 0.0
        @inbounds for p in 1:P
            w = isfinite(lw_new[p]) ? exp(lw_new[p] - lmax) : 0.0
            s1 += w
            s2 += w * w
        end
        log_inc = lmax + log(s1)
        ess = s2 > 0.0 ? (s1 * s1) / s2 : 0.0
        return (lw_new, log_inc, ess)
    end

    step_count = 0
    while γ_cur < 1.0 && step_count < Int(max_temps)
        step_count += 1
        dγ_max = 1.0 - γ_cur
        lw_full, log_inc_full, ess_full = _weights_and_ess(log_w, dγ_max)

        dγ = dγ_max
        lw_next = lw_full
        log_inc = log_inc_full
        if ess_full < ess_goal && step_count < Int(max_temps)
            lo = 0.0
            hi = dγ_max
            for _ in 1:30
                mid = 0.5 * (lo + hi)
                _, _, ess_mid = _weights_and_ess(log_w, mid)
                if ess_mid >= ess_goal
                    lo = mid
                else
                    hi = mid
                end
            end
            dγ = max(lo, 1e-4 * dγ_max)
            lw_next, log_inc, _ = _weights_and_ess(log_w, dγ)
        end

        γ_cur = min(1.0, γ_cur + dγ)
        push!(temps, γ_cur)
        log_Z += log_inc

        # Normalize weights
        ws = Vector{Float64}(undef, P)
        @inbounds for p in 1:P
            ws[p] = isfinite(lw_next[p]) ? exp(lw_next[p] - log_inc) : 0.0
        end
        w_sum = sum(ws)
        ws ./= max(w_sum, 1e-300)

        # Systematic resampling
        cdf = cumsum(ws)
        cdf[end] = 1.0
        u0 = rand(rng) / P
        anc = Vector{Int}(undef, P)
        j = 1
        for p in 1:P
            u = u0 + (p - 1) / P
            while j < P && cdf[j] < u
                j += 1
            end
            anc[p] = j
        end

        θs = [copy(θs[anc[p]]) for p in 1:P]
        ηs = [copy(ηs[anc[p]]) for p in 1:P]
        zs = [copy(zs[anc[p]]) for p in 1:P]
        lps = [lps[anc[p]] for p in 1:P]
        ljs = [ljs[anc[p]] for p in 1:P]
        lls = [lls[anc[p]] for p in 1:P]
        fill!(log_w, -log(Float64(P)))

        # Empirical unconstrained SDs for parameter rejuvenation
        prop_sd = Vector{Float64}(undef, np)
        for dim in 1:np
            m = sum(ηs[p][dim] for p in 1:P) / P
            sd = sqrt(sum((ηs[p][dim] - m)^2 for p in 1:P) / max(1, P - 1))
            prop_sd[dim] = max(0.05, 0.75 * sd)
        end

        # Rejuvenation moves at current inverse temperature γ_cur
        for _ in 1:Int(n_rejuv)
            for p in 1:P
                # Tempered ESS on z
                scaled_ll, ev_cnt = _ess_step!(zs[p], γ_cur * lls[p],
                                               zp -> γ_cur * eval_ll(θs[p], zp), rng)
                lls[p] = γ_cur > 0.0 ? scaled_ll / γ_cur : lls[p]
                tot_ess_evals += ev_cnt
                tot_ess_steps += 1

                # Tempered non-centered MH on θ (fixed z)
                η_prop = copy(ηs[p])
                for dim in 1:np
                    η_prop[dim] += prop_sd[dim] * randn(rng)
                end
                θ_prop, lp_prop, lj_prop = eval_lp_jac(η_prop)
                n_prop += 1
                if isfinite(lp_prop)
                    ll_prop = eval_ll(θ_prop, zs[p])
                    log_α = (γ_cur * ll_prop + lp_prop + lj_prop) -
                            (γ_cur * lls[p] + lps[p] + ljs[p])
                    if isfinite(log_α) && log(rand(rng)) < log_α
                        ηs[p] = η_prop
                        θs[p] = θ_prop
                        lps[p] = lp_prop
                        ljs[p] = lj_prop
                        lls[p] = ll_prop
                        n_acc += 1
                    end
                end
            end
        end
    end

    samples = Matrix{Float64}(undef, P, np)
    for p in 1:P, j in 1:np
        samples[p, j] = θs[p][j]
    end
    return _summarize_ncp(p_names, samples, lls, lps,
                          n_acc / max(1, n_prop), tot_ess_evals / max(1, tot_ess_steps),
                          :ncp_smc, log_Z, temps, Float64(P))
end

function ncp_smc(prob::SellkeProblem,
                 priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                 obs_model::AbstractObservationModel,
                 y_obs::AbstractVector{<:Real},
                 obs_times::AbstractVector{<:Real};
                 species = nothing,
                 mode::Symbol = :incidence,
                 kwargs...)::NCPInferenceResult
    ll_fn = _make_obs_ll_fn(obs_model, y_obs, obs_times; species = species, mode = mode)
    return ncp_smc(prob, priors, ll_fn; kwargs...)
end

function ncp_smc(prob::SellkeProblem,
                 priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                 obs_model::AbstractObservationModel,
                 obs_data::NamedTuple;
                 species = nothing,
                 mode::Symbol = :incidence,
                 kwargs...)::NCPInferenceResult
    y_vec = hasproperty(obs_data, :counts) ? obs_data.counts :
            hasproperty(obs_data, :y) ? obs_data.y :
            throw(ArgumentError("obs_data NamedTuple must have a `:counts` (or `:y`) field."))
    ts = _resolve_obs_times(prob, obs_model, obs_data, y_vec, mode)
    return ncp_smc(prob, priors, obs_model, y_vec, ts;
                   species = species, mode = mode, kwargs...)
end

# ---------------------------------------------------------------------------
# 3. Centered DA-MCMC & Ancillarity–Sufficiency Interweaving (ASIS)
#    (Neal & Roberts 2005; Yu & Meng 2011; Rippler 2025/2026)
# ---------------------------------------------------------------------------

@inline function _std_norm_invcdf(u::Float64)::Float64
    return Float64(Distributions.quantile(Distributions.Normal(), clamp(u, 1e-15, 1.0 - 1e-15)))
end

# Reconstruct GaussianSellkeNoise threshold coordinates z[1:n_thresh] under parameter vector `p_new`
# so that SellkeOrderStat reproduces the exact realized infection times of `sol` while drawing
# exact conditional tail thresholds for uninfected susceptibles (memoryless Exp(1) tail).
function _reconstruct_orderstat_thresholds!(z::Vector{Float64}, n_thresh::Int, n_dwell::Int,
                                            prob_new::SellkeProblem, sol::SellkeSolution,
                                            rng::AbstractRNG)
    report = prob_new.report
    sc = report.structural
    ad = sc.adapted
    length(sc.driven) == 1 ||
        throw(ArgumentError("Centered/ASIS exact threshold inversion requires a single driven susceptible class."))
    s_idx = sc.driven[1]
    S0 = Int(prob_new.u0[s_idx])
    plan = _get_cached_driven_plan(report, prob_new.exit_grouping)
    g_ids = plan.groups_by_class[s_idx]
    length(g_ids) == 1 ||
        throw(ArgumentError("Centered/ASIS exact threshold inversion requires a single driven exit group on the susceptible class."))
    grp = plan.groups[g_ids[1]]
    rx_set = Set(grp.rx_idxs)

    rgf!, has_params = _get_param_propensity_rgf(ad)
    pvec_new = _prob_pvec(prob_new)
    n_sp = length(ad.species_names)
    n_rx = length(ad.reactions)
    rates = zeros(Float64, n_rx)
    u_float = zeros(Float64, n_sp)
    gn_tmp = GaussianSellkeNoise(z, n_thresh, n_dwell)

    ts = sol.t
    us = sol.u
    n_pts = length(ts)

    acc_B = 0.0
    inf_k = 0
    for idx in 1:(n_pts - 1)
        dt = ts[idx + 1] - ts[idx]
        u_cur = us[idx]
        u_nxt = us[idx + 1]
        if dt > 0.0 && u_cur[s_idx] > 0
            @inbounds for j in 1:n_sp
                u_float[j] = Float64(u_cur[j])
            end
            _eval_prop_pvec!(rgf!, has_params, rates, u_float, pvec_new, ts[idx])
            tot_a = 0.0
            for r in rx_set
                tot_a += max(0.0, rates[r])
            end
            acc_B += tot_a * dt
        end
        dS = Int(u_cur[s_idx]) - Int(u_nxt[s_idx])
        if dS > 0
            for _ in 1:dS
                inf_k += 1
                pos = _gaussian_coord(gn_tmp, LANE_Q_ORD, grp.class_idx, grp.group_local - 1, inf_k)
                if pos > 0
                    Dk = max(1e-15, acc_B)
                    z[pos] = _std_norm_invcdf(-expm1(-Dk))
                end
                acc_B = 0.0
            end
        end
    end

    # First uninfected susceptible conditioned on surviving remaining cumulative pressure
    if inf_k < S0
        pos_tail = _gaussian_coord(gn_tmp, LANE_Q_ORD, grp.class_idx, grp.group_local - 1, inf_k + 1)
        if pos_tail > 0
            D_tail = max(0.0, acc_B) + (-log(max(1e-15, rand(rng))))
            z[pos_tail] = _std_norm_invcdf(-expm1(-D_tail))
        end
    end
    # Remaining untouched thresholds drawn fresh from N(0, 1)
    for k in (inf_k + 2):S0
        pos = _gaussian_coord(gn_tmp, LANE_Q_ORD, grp.class_idx, grp.group_local - 1, k)
        if pos > 0
            z[pos] = randn(rng)
        end
    end
    return z
end

function _centered_or_asis_mcmc(prob::SellkeProblem,
                                priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                                loglik_fn::Function,
                                mode_alg::Symbol;
                                n_samples::Integer = 400,
                                burnin::Integer = 150,
                                thin::Integer = 1,
                                proposal_scale::Real = 0.25,
                                latent_dim = :auto,
                                seed::Integer = 1,
                                init_params = nothing,
                                kwargs...)::NCPInferenceResult
    ns = Int(n_samples)
    nb = Int(burnin)
    th = max(1, Int(thin))
    np = length(priors)
    (ns >= 4 && nb >= 0 && np >= 1) ||
        throw(ArgumentError("Requires n_samples >= 4, burnin >= 0, and >= 1 prior."))

    ad = prob.report.structural.adapted
    sc = prob.report.structural
    length(sc.driven) == 1 ||
        throw(ArgumentError("`$mode_alg` requires a single driven susceptible class (e.g., SIR/SEIR)."))
    is_markov = _is_pure_markov(prob)
    pvec_base = _prob_pvec(prob)

    p_names = Symbol[first(pr) for pr in priors]
    p_dists = UnivariateDistribution[last(pr) for pr in priors]
    bijs = [_make_bijection(d) for d in p_dists]
    rng = Random.Xoshiro(UInt64(seed) ⊻ 0xbf58476d1ce4e5b9)

    dims = if latent_dim === :auto
        gaussian_noise_dim(prob)
    elseif latent_dim isa NamedTuple
        latent_dim
    else
        d_int = Int(latent_dim)
        (n_thresh = d_int ÷ 2, n_dwell = d_int - d_int ÷ 2, total_dim = d_int)
    end
    D = dims.total_dim
    fb_noise = SellkeNoise(seed, 1)

    function _make_pmap(θ::Vector{Float64})
        pmap = [ad.parameter_names[i] => pvec_base[i] for i in eachindex(ad.parameter_names)]
        for j in 1:np
            pidx = findfirst(==(p_names[j]), ad.parameter_names)
            pidx === nothing && throw(ArgumentError("Parameter :$(p_names[j]) not found."))
            pmap[pidx] = p_names[j] => θ[j]
        end
        return pmap
    end

    @inline function sim_and_ll(θ::Vector{Float64}, z::Vector{Float64})
        pmap = _make_pmap(θ)
        pr = SciMLBase.remake(prob; p = pmap)
        gn = GaussianSellkeNoise(z, dims.n_thresh, dims.n_dwell; fallback = fb_noise)
        sol = SciMLBase.solve(pr, SellkeOrderStat(); noise = gn, save_events = true, kwargs...)
        ll = Float64(loglik_fn(sol))
        return (sol, isfinite(ll) ? ll : -Inf)
    end

    @inline function eval_path_ll(sol::SellkeSolution, θ::Vector{Float64})::Float64
        pmap = _make_pmap(θ)
        ll = is_markov ? loglikelihood_jump_path(sol, pmap) : loglikelihood_sellke_path(sol, pmap)
        return isfinite(ll) ? Float64(ll) : -Inf
    end

    @inline function eval_lp_jac(η::Vector{Float64})
        θ = Vector{Float64}(undef, np)
        lp = 0.0
        lj = 0.0
        for j in 1:np
            xj, jval = _from_unconstrained(bijs[j], η[j])
            θ[j] = xj
            lp += Float64(Distributions.logpdf(p_dists[j], xj))
            lj += jval
        end
        return (θ, lp, lj)
    end

    # Initialize
    θ_cur = init_params !== nothing ? Float64[Float64(init_params[j]) for j in 1:np] :
            Float64[Float64(mean(d)) for d in p_dists]
    η_cur = [_to_unconstrained(bijs[j], θ_cur[j]) for j in 1:np]
    θ_cur, lp_cur, lj_cur = eval_lp_jac(η_cur)
    z_cur = randn(rng, D)
    sol_cur, ll_cur = sim_and_ll(θ_cur, z_cur)
    for _ in 1:40
        isfinite(ll_cur) && break
        z_cur = randn(rng, D)
        sol_cur, ll_cur = sim_and_ll(θ_cur, z_cur)
    end
    isfinite(ll_cur) || throw(ArgumentError("Could not find finite initial observation log-likelihood."))

    step_c = fill(Float64(proposal_scale), np)
    step_nc = fill(Float64(proposal_scale), np)
    n_prop = 0
    n_acc = 0
    tot_ess_evals = 0
    tot_ess_steps = 0

    total_iters = nb + ns * th
    samples = Matrix{Float64}(undef, ns, np)
    logliks = Vector{Float64}(undef, ns)
    logpriors = Vector{Float64}(undef, ns)
    keep_idx = 0

    for it in 1:total_iters
        # 1. Trajectory update: ESS on z | (θ, y_obs)
        ll_cur, ev_cnt = _ess_step!(z_cur, ll_cur, zp -> sim_and_ll(θ_cur, zp)[2], rng)
        sol_cur, ll_cur = sim_and_ll(θ_cur, z_cur)
        tot_ess_evals += ev_cnt
        tot_ess_steps += 1

        # 2. Centered parameter update: θ | (X = sol_cur, y_obs) holding trajectory fixed
        path_ll_cur = eval_path_ll(sol_cur, θ_cur)
        η_prop = copy(η_cur)
        for j in 1:np
            η_prop[j] += step_c[j] * randn(rng)
        end
        θ_prop, lp_prop, lj_prop = eval_lp_jac(η_prop)
        n_prop += 1
        acc_c = false
        if isfinite(lp_prop)
            path_ll_prop = eval_path_ll(sol_cur, θ_prop)
            log_α = (path_ll_prop + lp_prop + lj_prop) - (path_ll_cur + lp_cur + lj_cur)
            if isfinite(log_α) && log(rand(rng)) < log_α
                η_cur = η_prop
                θ_cur = θ_prop
                lp_cur = lp_prop
                lj_cur = lj_prop
                # Exact inverse-Sellke threshold reconstruction for θ_prop on fixed trajectory sol_cur
                pr_new = SciMLBase.remake(prob; p = _make_pmap(θ_cur))
                _reconstruct_orderstat_thresholds!(z_cur, dims.n_thresh, dims.n_dwell, pr_new, sol_cur, rng)
                sol_cur, ll_cur = sim_and_ll(θ_cur, z_cur)
                n_acc += 1
                acc_c = true
            end
        end
        if it <= nb
            adj = exp((acc_c ? 0.70 : -0.30) / sqrt(Float64(it) + 10.0))
            for j in 1:np
                step_c[j] = clamp(step_c[j] * adj, 1e-3, 3.0)
            end
        end

        # 3. For ASIS: also perform a Non-Centered parameter update θ | (z_cur, y_obs)
        if mode_alg === :asis_sellke_mcmc
            η_prop2 = copy(η_cur)
            for j in 1:np
                η_prop2[j] += step_nc[j] * randn(rng)
            end
            θ_prop2, lp_prop2, lj_prop2 = eval_lp_jac(η_prop2)
            n_prop += 1
            acc_nc = false
            if isfinite(lp_prop2)
                sol_prop2, ll_prop2 = sim_and_ll(θ_prop2, z_cur)
                log_α2 = (ll_prop2 + lp_prop2 + lj_prop2) - (ll_cur + lp_cur + lj_cur)
                if isfinite(log_α2) && log(rand(rng)) < log_α2
                    η_cur = η_prop2
                    θ_cur = θ_prop2
                    lp_cur = lp_prop2
                    lj_cur = lj_prop2
                    sol_cur = sol_prop2
                    ll_cur = ll_prop2
                    n_acc += 1
                    acc_nc = true
                end
            end
            if it <= nb
                adj2 = exp((acc_nc ? 0.70 : -0.30) / sqrt(Float64(it) + 10.0))
                for j in 1:np
                    step_nc[j] = clamp(step_nc[j] * adj2, 1e-3, 3.0)
                end
            end
        end

        if it > nb && ((it - nb) % th == 0)
            keep_idx += 1
            for j in 1:np
                samples[keep_idx, j] = θ_cur[j]
            end
            logliks[keep_idx] = ll_cur
            logpriors[keep_idx] = lp_cur
        end
    end

    return _summarize_ncp(p_names, samples, logliks, logpriors,
                          n_acc / max(1, n_prop), tot_ess_evals / max(1, tot_ess_steps),
                          mode_alg, NaN, Float64[], nothing)
end

"""
    centered_da_mcmc(prob::SellkeProblem, priors, obs_model, obs_data;
                     n_samples = 400, burnin = 150, seed = 1, kwargs...) -> NCPInferenceResult

Centered Data-Augmentation MCMC for partially observed single-driven-class
epidemics: alternates Elliptical Slice Sampling over latent trajectories `X | (θ, y_obs)`
with **centered** parameter updates `θ | (X, y_obs)` holding the realized jump path fixed
(evaluated via exact `loglikelihood_jump_path` / `loglikelihood_sellke_path` followed by
exact inverse-Sellke threshold reconstruction).

Strong when observations tightly constrain the realized trajectory (where global
non-centering can slow down); compare with [`ncp_elliptical_slice`](@ref) and
[`asis_sellke_mcmc`](@ref).
"""
function centered_da_mcmc(prob::SellkeProblem,
                          priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                          loglik_fn::Function; kwargs...)::NCPInferenceResult
    return _centered_or_asis_mcmc(prob, priors, loglik_fn, :centered_da_mcmc; kwargs...)
end

function centered_da_mcmc(prob::SellkeProblem,
                          priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                          obs_model::AbstractObservationModel,
                          y_obs::AbstractVector{<:Real},
                          obs_times::AbstractVector{<:Real};
                          species = nothing, mode::Symbol = :incidence, kwargs...)::NCPInferenceResult
    ll_fn = _make_obs_ll_fn(obs_model, y_obs, obs_times; species = species, mode = mode)
    return centered_da_mcmc(prob, priors, ll_fn; kwargs...)
end

function centered_da_mcmc(prob::SellkeProblem,
                          priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                          obs_model::AbstractObservationModel,
                          obs_data::NamedTuple;
                          species = nothing, mode::Symbol = :incidence, kwargs...)::NCPInferenceResult
    y_vec = hasproperty(obs_data, :counts) ? obs_data.counts :
            hasproperty(obs_data, :y) ? obs_data.y :
            throw(ArgumentError("obs_data NamedTuple must have a `:counts` (or `:y`) field."))
    ts = _resolve_obs_times(prob, obs_model, obs_data, y_vec, mode)
    return centered_da_mcmc(prob, priors, obs_model, y_vec, ts;
                            species = species, mode = mode, kwargs...)
end

"""
    asis_sellke_mcmc(prob::SellkeProblem, priors, obs_model, obs_data;
                     n_samples = 400, burnin = 150, seed = 1, kwargs...) -> NCPInferenceResult

Ancillarity–Sufficiency Interweaving Strategy (ASIS; Yu & Meng 2011) for Sellke
epidemics: interweaves a **centered** `θ | X` update (exact path likelihood +
inverse-Sellke threshold reconstruction) with a **non-centered** `θ | z` update
(fixed `GaussianSellkeNoise` tape) and Elliptical Slice Sampling over `z`, combining
strong mixing under *both* weak/noisy and tight/high-precision surveillance data.
"""
function asis_sellke_mcmc(prob::SellkeProblem,
                          priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                          loglik_fn::Function; kwargs...)::NCPInferenceResult
    return _centered_or_asis_mcmc(prob, priors, loglik_fn, :asis_sellke_mcmc; kwargs...)
end

function asis_sellke_mcmc(prob::SellkeProblem,
                          priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                          obs_model::AbstractObservationModel,
                          y_obs::AbstractVector{<:Real},
                          obs_times::AbstractVector{<:Real};
                          species = nothing, mode::Symbol = :incidence, kwargs...)::NCPInferenceResult
    ll_fn = _make_obs_ll_fn(obs_model, y_obs, obs_times; species = species, mode = mode)
    return asis_sellke_mcmc(prob, priors, ll_fn; kwargs...)
end

function asis_sellke_mcmc(prob::SellkeProblem,
                          priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                          obs_model::AbstractObservationModel,
                          obs_data::NamedTuple;
                          species = nothing, mode::Symbol = :incidence, kwargs...)::NCPInferenceResult
    y_vec = hasproperty(obs_data, :counts) ? obs_data.counts :
            hasproperty(obs_data, :y) ? obs_data.y :
            throw(ArgumentError("obs_data NamedTuple must have a `:counts` (or `:y`) field."))
    ts = _resolve_obs_times(prob, obs_model, obs_data, y_vec, mode)
    return asis_sellke_mcmc(prob, priors, obs_model, y_vec, ts;
                            species = species, mode = mode, kwargs...)
end
