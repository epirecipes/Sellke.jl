# ===========================================================================
# Ecosystem Interoperability, Fast L-BFGS MAP, Laplace Approximation &
# Warm-Started Multi-Chain NUTS (Sellke.Experimental)
#
# Provides:
#   1. Unified `AbstractSellkePosterior` interface (bridged automatically to
#      `LogDensityProblems.jl` via `ext/SellkeLogDensityProblemsExt.jl` for
#      zero-glue interop with `AdvancedHMC`, `DynamicHMC`, `Pathfinder`, `Turing`).
#   2. `sellke_map(post, q0)`: self-contained two-loop L-BFGS optimizer with
#      Armijo backtracking line search finding the posterior mode q*.
#   3. `sellke_laplace(post, q0)`: Gaussian Laplace approximation around q*
#      with exact central-difference Hessian of the analytical gradient,
#      eigenvalue-floored SPD covariance Σ = H_reg^{-1}, validity flags
#      (`hessian_valid`, `min_raw_eig`, `n_failed_cols`), and Laplace log
#      marginal evidence (NaN whenever MAP failed, any Hessian column failed,
#      or the unregularized Hessian is indefinite).
#   4. `sellke_warmstart_nuts(post, q0)`: initializes multi-chain NUTS inside
#      the high-probability typical set around a validated Laplace or ADVI
#      center, reporting Vehtari split folded R̂ and summed within-chain ESS.
# ===========================================================================

using LinearAlgebra: Symmetric, Diagonal, diag, eigen, cholesky, norm

"""
    SellkeMAPResult

Result returned by `sellke_map`:
- `mode::Vector{Float64}`: estimated posterior mode `q*`.
- `logp::Float64`: log-posterior at `mode`.
- `grad_norm::Float64`: Euclidean norm `‖∇ log π(q*)‖₂`.
- `iterations::Int`, `converged::Bool`, `n_evals::Int`.
"""
struct SellkeMAPResult
    mode::Vector{Float64}
    logp::Float64
    grad_norm::Float64
    iterations::Int
    converged::Bool
    n_evals::Int
end

"""
    sellke_map(post, q0; max_iters = 250, grad_tol = 1e-6, history = 10,
               step_init = 1.0, max_backtracks = 25) -> SellkeMAPResult

Find the unconstrained posterior mode `q* = argmax_q log π(q | y)` using a
self-contained two-loop L-BFGS quasi-Newton optimizer with Armijo backtracking
line search and automatic L-BFGS memory reset whenever a curvature pair is
non-positive.
"""
function sellke_map(post, q0::AbstractVector{<:Real};
                    max_iters::Integer = 250,
                    grad_tol::Real = 1e-6,
                    history::Integer = 10,
                    step_init::Real = 1.0,
                    max_backtracks::Integer = 25)::SellkeMAPResult
    D = posterior_dim(post)
    length(q0) == D || throw(DimensionMismatch("Expected q0 of length $D, got $(length(q0))."))
    (max_iters >= 1 && grad_tol > 0.0 && history >= 1 && step_init > 0.0 && max_backtracks >= 1) ||
        throw(ArgumentError("Invalid optimizer hyperparameters in sellke_map."))

    q = Float64.(q0)
    r = logdensity_and_gradient(post, q)
    n_evals = 1
    (isfinite(r.logp) && all(isfinite, r.grad)) ||
        throw(ArgumentError("sellke_map requires finite log-density and finite gradient at initial point q0."))

    lp = r.logp
    g = copy(r.grad)
    gnorm = norm(g)

    s_hist = Vector{Vector{Float64}}()
    y_hist = Vector{Vector{Float64}}()
    ρ_hist = Float64[]

    converged = gnorm <= grad_tol
    iter = 0
    while !converged && iter < max_iters
        iter += 1
        m = length(s_hist)
        q_vec = copy(g)
        αs = zeros(Float64, m)
        for i in m:-1:1
            α = ρ_hist[i] * dot(s_hist[i], q_vec)
            αs[i] = α
            @. q_vec -= α * y_hist[i]
        end
        γ = if m > 0
            yy = dot(y_hist[m], y_hist[m])
            yy > 1e-30 ? (dot(s_hist[m], y_hist[m]) / yy) : 1.0
        else
            1.0 / max(1.0, gnorm)
        end
        dir = γ .* q_vec
        for i in 1:m
            β = ρ_hist[i] * dot(y_hist[i], dir)
            @. dir += s_hist[i] * (αs[i] - β)
        end

        slope = dot(g, dir)
        if !isfinite(slope) || slope <= 0.0
            empty!(s_hist); empty!(y_hist); empty!(ρ_hist)
            dir = g ./ max(1.0, gnorm)
            slope = dot(g, dir)
        end

        α_step = Float64(step_init)
        c1 = 1e-4
        accepted = false
        q_new = similar(q)
        lp_new = -Inf
        g_new = similar(g)
        for _ in 1:max_backtracks
            @. q_new = q + α_step * dir
            rn = logdensity_and_gradient(post, q_new)
            n_evals += 1
            if isfinite(rn.logp) && all(isfinite, rn.grad) && rn.logp >= lp + c1 * α_step * slope
                lp_new = rn.logp
                g_new .= rn.grad
                accepted = true
                break
            end
            α_step *= 0.5
        end
        if !accepted
            # Armijo-checked steepest-ascent fallback
            α_tiny = 1e-6 / max(1.0, gnorm)
            gg = dot(g, g)
            @. q_new = q + α_tiny * g
            rn = logdensity_and_gradient(post, q_new)
            n_evals += 1
            if isfinite(rn.logp) && all(isfinite, rn.grad) && rn.logp >= lp + c1 * α_tiny * gg
                lp_new = rn.logp
                g_new .= rn.grad
                accepted = true
            else
                break
            end
        end

        s_vec = q_new .- q
        y_vec = g .- g_new
        sy = dot(s_vec, y_vec)
        if isfinite(sy) && sy > 1e-12 * norm(s_vec) * norm(y_vec)
            if length(s_hist) == history
                popfirst!(s_hist); popfirst!(y_hist); popfirst!(ρ_hist)
            end
            push!(s_hist, s_vec)
            push!(y_hist, y_vec)
            push!(ρ_hist, 1.0 / sy)
        else
            empty!(s_hist); empty!(y_hist); empty!(ρ_hist)
        end

        q .= q_new
        lp = lp_new
        g .= g_new
        gnorm = norm(g)
        if gnorm <= grad_tol || norm(s_vec) <= 1e-12 * max(1.0, norm(q))
            converged = gnorm <= grad_tol
            break
        end
    end

    return SellkeMAPResult(q, lp, gnorm, iter, converged, n_evals)
end

"""
    SellkeLaplaceResult

Gaussian Laplace approximation `N(mode, cov)` around the posterior mode `q*`:
- `mode::Vector{Float64}`, `logp_mode::Float64`: mode and log-posterior value.
- `hessian::Matrix{Float64}`: raw symmetrized negative Hessian `H = -∇² log π(q*)`.
- `cov::Matrix{Float64}`, `std::Vector{Float64}`, `chol_lower::Matrix{Float64}`:
  positive-definite regularized inverse Hessian `Σ = H_reg^{-1}` and Cholesky factor.
- `min_raw_eig::Float64`: smallest eigenvalue of the unregularized Hessian.
- `n_failed_cols::Int`: number of Hessian columns where finite differences hit invalid support.
- `hessian_valid::Bool`: `true` iff MAP converged, `n_failed_cols == 0`, and `min_raw_eig > 0`.
- `log_marginal_approx::Float64`: Laplace log marginal evidence
  `logp(q*) + (D/2) log(2π) - (1/2) ∑ log λ_i` when `hessian_valid`, else `NaN`.
"""
struct SellkeLaplaceResult
    mode::Vector{Float64}
    logp_mode::Float64
    hessian::Matrix{Float64}
    cov::Matrix{Float64}
    std::Vector{Float64}
    chol_lower::Matrix{Float64}
    min_raw_eig::Float64
    n_failed_cols::Int
    hessian_valid::Bool
    log_marginal_approx::Float64
    converged::Bool
    map_iterations::Int
    n_evals::Int
end

"""
    sample_laplace(lap::SellkeLaplaceResult, n_draws::Integer; seed = 1) -> Matrix{Float64}

Draw `n_draws` i.i.d. samples (`n_draws × D`) from the Gaussian Laplace approximation.
"""
function sample_laplace(lap::SellkeLaplaceResult, n_draws::Integer; seed::Integer = 1)::Matrix{Float64}
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1."))
    D = length(lap.mode)
    rng = MersenneTwister(Int(seed))
    Z = randn(rng, D, Int(n_draws))
    draws = Matrix{Float64}(undef, Int(n_draws), D)
    X = lap.chol_lower * Z
    @inbounds for i in 1:Int(n_draws), j in 1:D
        draws[i, j] = lap.mode[j] + X[j, i]
    end
    return draws
end

"""
    sellke_laplace(post, q0; cov_type = :full, fd_eps = 1e-5, ridge = 1e-6,
                   max_iters = 250, grad_tol = 1e-6) -> SellkeLaplaceResult

Compute the Laplace Gaussian approximation around the L-BFGS posterior mode `q*`.
Returns `log_marginal_approx = NaN` and `hessian_valid = false` whenever MAP
did not converge, any Hessian column failed, or the raw Hessian is indefinite,
while still providing a regularized SPD `cov` for warm-starting samplers.
"""
function sellke_laplace(post, q0::AbstractVector{<:Real};
                        cov_type::Symbol = :full,
                        fd_eps::Real = 1e-5,
                        ridge::Real = 1e-6,
                        max_iters::Integer = 250,
                        grad_tol::Real = 1e-6)::SellkeLaplaceResult
    cov_type in (:full, :diag) || throw(ArgumentError("cov_type must be :full or :diag."))
    (fd_eps > 0.0 && ridge > 0.0) || throw(ArgumentError("fd_eps and ridge must be > 0."))

    map_res = sellke_map(post, q0; max_iters = max_iters, grad_tol = grad_tol)
    qstar = map_res.mode
    D = length(qstar)
    H = zeros(Float64, D, D)
    n_evals = map_res.n_evals
    h_base = Float64(fd_eps)
    n_failed_cols = 0

    qp = copy(qstar)
    qm = copy(qstar)
    for j in 1:D
        h = h_base * max(1.0, abs(qstar[j]))
        col_ok = false
        for _ in 1:10
            qp[j] = qstar[j] + h
            qm[j] = qstar[j] - h
            rp = logdensity_and_gradient(post, qp)
            rm = logdensity_and_gradient(post, qm)
            n_evals += 2
            if isfinite(rp.logp) && isfinite(rm.logp) && all(isfinite, rp.grad) && all(isfinite, rm.grad)
                if cov_type === :diag
                    H[j, j] = -(rp.grad[j] - rm.grad[j]) / (2.0 * h)
                else
                    @inbounds for i in 1:D
                        H[i, j] = -(rp.grad[i] - rm.grad[i]) / (2.0 * h)
                    end
                end
                col_ok = true
                break
            end
            h *= 0.25
        end
        qp[j] = qstar[j]
        qm[j] = qstar[j]
        if !col_ok
            n_failed_cols += 1
            H[j, j] = max(Float64(ridge), 1.0)
        end
    end

    H_sym = 0.5 .* (H .+ H')
    eig = eigen(Symmetric(H_sym))
    min_raw_eig = minimum(eig.values)
    hessian_valid = map_res.converged && (n_failed_cols == 0) && (min_raw_eig > 0.0)
    vals = max.(eig.values, Float64(ridge))
    V = eig.vectors
    cov = V * Diagonal(1.0 ./ vals) * V'
    cov = 0.5 .* (cov .+ cov')
    L = Matrix(cholesky(Symmetric(cov)).L)
    stds = sqrt.(max.(diag(cov), 1e-30))
    log_marg = if hessian_valid
        map_res.logp + 0.5 * Float64(D) * log(2.0 * pi) - 0.5 * sum(log, eig.values)
    else
        NaN
    end

    return SellkeLaplaceResult(
        qstar, map_res.logp, H_sym, cov, stds, L,
        min_raw_eig, n_failed_cols, hessian_valid, log_marg,
        map_res.converged, map_res.iterations, n_evals,
    )
end

"""
    sellke_warmstart_nuts(post, q0;
                          n_chains = 4, n_samples = 500, n_warmup = 250,
                          init = :laplace, jitter_scale = 0.25,
                          max_tree_depth = 6, seed = 1)

Warm-start multi-chain NUTS around a fast Laplace (`init = :laplace`) or
Mean-Field ADVI (`init = :advi`) approximation, validating both finite
log-density and finite gradients for every chain's starting point (falling back
to verified `center` or `q0`). Reports rank-normalized split folded Vehtari `R̂`
across chains alongside `ess_summed_chains` (sum of per-chain Geyer IPS ESS).
"""
function sellke_warmstart_nuts(post, q0::AbstractVector{<:Real};
                               n_chains::Integer = 4,
                               n_samples::Integer = 500,
                               n_warmup::Integer = 250,
                               init::Symbol = :laplace,
                               jitter_scale::Real = 0.25,
                               max_tree_depth::Integer = 6,
                               seed::Integer = 1)
    init in (:laplace, :advi) || throw(ArgumentError("init must be :laplace or :advi."))
    n_chains >= 2 || throw(ArgumentError("n_chains must be >= 2 for multi-chain diagnostics."))
    D = posterior_dim(post)
    q0f = Float64.(q0)
    rng = MersenneTwister(Int(seed))

    center, scale_vec, warm_obj = if init === :laplace
        lap = sellke_laplace(post, q0f; cov_type = :diag)
        (lap.mode, lap.std, lap)
    else
        adv = sellke_advi(post, q0f; n_iters = 300, n_mc = 4, lr = 0.03,
                          mode = :meanfield, seed = Int(seed) + 999)
        (adv.μ, adv.sd, adv)
    end

    @inline function _is_valid_state(x::Vector{Float64})::Bool
        rx = logdensity_and_gradient(post, x)
        return isfinite(rx.logp) && all(isfinite, rx.grad)
    end

    fallback = if _is_valid_state(center)
        center
    elseif _is_valid_state(q0f)
        q0f
    else
        throw(ArgumentError("Neither warm-start center nor initial point q0 has finite log-density and finite gradient."))
    end

    chains = Vector{SellkeMCMCResult}(undef, Int(n_chains))
    for c in 1:Int(n_chains)
        qc = copy(fallback)
        js = Float64(jitter_scale)
        for _ in 1:12
            cand = fallback .+ js .* scale_vec .* randn(rng, D)
            if _is_valid_state(cand)
                qc = cand
                break
            end
            js *= 0.5
        end
        chains[c] = sellke_nuts(post, qc;
                                n_samples = n_samples, n_warmup = n_warmup,
                                max_tree_depth = max_tree_depth,
                                seed = Int(seed) + 100 * c)
    end

    pooled = reduce(vcat, [ch.samples for ch in chains])
    rhats = [vehtari_rhat([view(ch.samples, :, j) for ch in chains]).rhat for j in 1:D]
    ess_summed = [sum(ch.ess[j] for ch in chains) for j in 1:D]
    return (
        warmstart = warm_obj,
        chains = chains,
        samples = pooled,
        mean = vec(mean(pooled; dims = 1)),
        std = vec(std(pooled; dims = 1)),
        vehtari_rhat = rhats,
        max_rhat = maximum(rhats),
        ess_summed_chains = ess_summed,
        ess_total = ess_summed, # backwards-compatible alias (summed within-chain IPS ESS)
        min_ess = minimum(ess_summed),
    )
end
