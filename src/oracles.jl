# ===========================================================================
# Exact Small-Population Finite-State CTMC Oracles & Block-Exponential Sensitivities
# (Sellke_Catalyst_Implementation_Specification.md §10.3;
#  Differentiable_Sellke_Agent_Based_Models.md §12.2; Ball 1986)
# ===========================================================================

"""
    ExactCTMCOracle

Independent finite-state continuous-time Markov chain (CTMC) oracle storing:
- `states::Vector{Vector{Int}}`: reachable discrete states (count vectors or node-state vectors)
- `state_index::Dict{Vector{Int}, Int}`: inverse lookup `state => row_index`
- `Q::Matrix{Float64}`: dense row-stochastic CTMC generator (`Q[i, j] >= 0` for `i != j`, row sums 0)
- `dQ::Dict{Symbol, Matrix{Float64}}`: parameter derivative matrices `∂Q / ∂θ_k`
- `initial_index::Int`: index of the initial state `u0`
- `species_names::Vector{Symbol}`: species (or node) labels
"""
struct ExactCTMCOracle
    states::Vector{Vector{Int}}
    state_index::Dict{Vector{Int}, Int}
    Q::Matrix{Float64}
    dQ::Dict{Symbol, Matrix{Float64}}
    initial_index::Int
    species_names::Vector{Symbol}
end

function Base.show(io::IO, o::ExactCTMCOracle)
    n_abs = count(i -> o.Q[i, i] == 0.0, 1:size(o.Q, 1))
    print(io, "ExactCTMCOracle(n_states=$(length(o.states)), n_absorbing=$(n_abs), derivs=$(sort(collect(keys(o.dQ)))))")
end

function _dense_net_stoich(ad::AdaptedSystem)::Vector{Vector{Int}}
    n_sp = length(ad.species_names)
    res = Vector{Vector{Int}}(undef, length(ad.reactions))
    for (r, rx) in enumerate(ad.reactions)
        v = zeros(Int, n_sp)
        for (si, dn) in rx.net
            v[si] += dn
        end
        res[r] = v
    end
    return res
end

@inline function _eval_prop_pvec!(rgf!, has_params::Bool, out::Vector{Float64},
                                  u::Vector{Float64}, pvec::Vector{Float64}, t::Float64)
    if has_params
        rgf!(out, u, pvec, t)
    else
        rgf!(out, u, t)
    end
    return out
end

function _assemble_ctmc_generator(states::Vector{Vector{Int}},
                                  state_index::Dict{Vector{Int}, Int},
                                  net_stoich::Vector{Vector{Int}},
                                  rgf!, has_params::Bool,
                                  pvals::Vector{Float64})
    n = length(states)
    n_rx = length(net_stoich)
    Q = zeros(Float64, n, n)
    rates = zeros(Float64, n_rx)
    u_float = zeros(Float64, length(states[1]))
    u_next = similar(states[1])
    for i in 1:n
        st = states[i]
        @inbounds for k in eachindex(st)
            u_float[k] = Float64(st[k])
        end
        _eval_prop_pvec!(rgf!, has_params, rates, u_float, pvals, 0.0)
        row_sum = 0.0
        for r in 1:n_rx
            rate = rates[r]
            rate > 0.0 || continue
            ns = net_stoich[r]
            feasible = true
            @inbounds for k in eachindex(st)
                val = st[k] + ns[k]
                u_next[k] = val
                if val < 0
                    feasible = false
                    break
                end
            end
            feasible || continue
            j = get(state_index, u_next, 0)
            if j > 0 && j != i
                Q[i, j] += rate
                row_sum += rate
            end
        end
        Q[i, i] = -row_sum
    end
    return Q
end

"""
    build_ctmc_oracle(prob::SellkeProblem; max_states::Int = 5000,
                      params = nothing, fd_eps::Float64 = 1e-6) -> ExactCTMCOracle

Independently enumerate the finite reachable state space of a small autonomous
Markovian `SellkeProblem` via BFS directly from its stoichiometry and stochastic
propensities (never invoking any Sellke solver backend), build the dense CTMC
generator `Q`, and compute generator parameter derivatives `dQ[param]` for all
(or selected `params`) parameters.
"""
function _prob_pvec(prob::SellkeProblem)::Vector{Float64}
    ad = prob.report.structural.adapted
    pdict = resolve_parameters(ad, prob.p)
    return Float64[pdict[p] for p in ad.parameters]
end

function _is_pure_markov(prob::SellkeProblem)::Bool
    auto_specs = compile_autonomous_exits(prob.report)
    return all(sp -> (sp.policy === :markov || sp.policy === :absorbing), values(auto_specs)) &&
           isempty(_compile_driven_thresholds(prob.report))
end

function build_ctmc_oracle(prob::SellkeProblem;
                           max_states::Int = 5000,
                           params = nothing,
                           fd_eps::Float64 = 1e-6)
    ad = prob.report.structural.adapted
    if !ad.is_autonomous || any(rx -> rx.time_dependent, ad.reactions)
        throw(ArgumentError("`build_ctmc_oracle` requires an autonomous Markovian model."))
    end
    if _has_problem_flow(prob) || _has_problem_interventions(prob) || _has_infectivity_kernels(ad)
        throw(ArgumentError("`build_ctmc_oracle` does not support `@flow`, `@interventions`, or `@infectivity`."))
    end
    if !_is_pure_markov(prob)
        throw(ArgumentError("`build_ctmc_oracle` applies to pure Markovian CTMC models (no non-exponential passage times)."))
    end

    rgf!, has_params = _get_param_propensity_rgf(ad)
    pvec = _prob_pvec(prob)
    net_stoich = _dense_net_stoich(ad)
    n_sp = length(ad.species_names)
    n_rx = length(ad.reactions)

    u0 = Int.(prob.u0)
    states = Vector{Vector{Int}}([copy(u0)])
    state_index = Dict{Vector{Int}, Int}(copy(u0) => 1)
    queue = Vector{Int}([1])
    head = 1
    rates = zeros(Float64, n_rx)
    u_float = zeros(Float64, n_sp)

    while head <= length(queue)
        idx = queue[head]
        head += 1
        st = states[idx]
        @inbounds for k in 1:n_sp
            u_float[k] = Float64(st[k])
        end
        _eval_prop_pvec!(rgf!, has_params, rates, u_float, pvec, 0.0)
        for r in 1:n_rx
            rates[r] > 0.0 || continue
            ns = net_stoich[r]
            u_next = Vector{Int}(undef, n_sp)
            feasible = true
            @inbounds for k in 1:n_sp
                v = st[k] + ns[k]
                u_next[k] = v
                if v < 0
                    feasible = false
                    break
                end
            end
            feasible || continue
            if !haskey(state_index, u_next)
                length(states) >= max_states && throw(ArgumentError(
                    "`build_ctmc_oracle` exceeded max_states=$max_states; model state space may be unbounded or too large."))
                push!(states, u_next)
                new_idx = length(states)
                state_index[u_next] = new_idx
                push!(queue, new_idx)
            end
        end
    end

    Q = _assemble_ctmc_generator(states, state_index, net_stoich, rgf!, has_params, pvec)

    # Parameter derivative matrices ∂Q / ∂θ_k via central finite differences on exact propensities
    pnames = ad.parameter_names
    target_params = params === nothing ? pnames : Symbol[Symbol(p) for p in params]
    dQ = Dict{Symbol, Matrix{Float64}}()
    p_plus = copy(pvec)
    p_minus = copy(pvec)
    for psym in target_params
        pidx = findfirst(==(psym), pnames)
        pidx === nothing && throw(ArgumentError("Parameter :$psym not found in model parameters $(pnames)."))
        val = pvec[pidx]
        h = max(fd_eps, fd_eps * abs(val))
        p_plus .= pvec
        p_minus .= pvec
        p_plus[pidx] = val + h
        p_minus[pidx] = val - h
        Qp = _assemble_ctmc_generator(states, state_index, net_stoich, rgf!, has_params, p_plus)
        Qm = _assemble_ctmc_generator(states, state_index, net_stoich, rgf!, has_params, p_minus)
        dQ_mat = (Qp .- Qm) ./ (2.0 * h)
        # Enforce exact zero row-sum conservation on derivative generator
        for i in 1:size(dQ_mat, 1)
            dQ_mat[i, i] = 0.0
            dQ_mat[i, i] = -sum(@view dQ_mat[i, :])
        end
        dQ[psym] = dQ_mat
    end

    return ExactCTMCOracle(states, state_index, Q, dQ, 1, copy(ad.species_names))
end

"""
    build_network_sir_ctmc_oracle(W::AbstractMatrix{<:Real}, γ::AbstractVector{<:Real},
                                  init_infected::AbstractVector{<:Integer};
                                  max_states::Int = 5000) -> ExactCTMCOracle

Build an exact labelled finite-state CTMC oracle over reachable configurations in
`{0 = S, 1 = I, 2 = R}^N` for Markov network SIR where infected node `j` exerts
hazard `W[i, j]` on susceptible node `i` and recovers at rate `γ[j]`.

Computes exact analytic generator derivative matrices:
- `dQ[:β_scale]`: derivative w.r.t. global transmission scaling `c` at `c = 1` (`W -> c * W`)
- `dQ[:γ_scale]`: derivative w.r.t. global recovery scaling `c` at `c = 1` (`γ -> c * γ`)
"""
function build_network_sir_ctmc_oracle(W::AbstractMatrix{<:Real},
                                       γ::AbstractVector{<:Real},
                                       init_infected::AbstractVector{<:Integer};
                                       max_states::Int = 5000)
    N = size(W, 1)
    size(W, 2) == N || throw(ArgumentError("W must be square; got $(size(W))."))
    length(γ) == N || throw(ArgumentError("γ length $(length(γ)) != N=$N."))
    Wf = Float64.(W)
    γf = Float64.(γ)

    u0 = zeros(Int, N)
    for j in init_infected
        (1 <= j <= N) || throw(ArgumentError("Invalid initial infected node $j for N=$N."))
        u0[j] = 1
    end

    states = Vector{Vector{Int}}([copy(u0)])
    state_index = Dict{Vector{Int}, Int}(copy(u0) => 1)
    queue = Int[1]
    head = 1

    while head <= length(queue)
        idx = queue[head]
        head += 1
        st = states[idx]
        # Infections: S (0) -> I (1)
        for i in 1:N
            st[i] == 0 || continue
            lam = 0.0
            @inbounds for j in 1:N
                if st[j] == 1 && j != i
                    lam += Wf[i, j]
                end
            end
            if lam > 0.0
                nxt = copy(st)
                nxt[i] = 1
                if !haskey(state_index, nxt)
                    length(states) >= max_states && throw(ArgumentError(
                        "`build_network_sir_ctmc_oracle` exceeded max_states=$max_states."))
                    push!(states, nxt)
                    state_index[nxt] = length(states)
                    push!(queue, length(states))
                end
            end
        end
        # Recoveries: I (1) -> R (2)
        for j in 1:N
            if st[j] == 1 && γf[j] > 0.0
                nxt = copy(st)
                nxt[j] = 2
                if !haskey(state_index, nxt)
                    length(states) >= max_states && throw(ArgumentError(
                        "`build_network_sir_ctmc_oracle` exceeded max_states=$max_states."))
                    push!(states, nxt)
                    state_index[nxt] = length(states)
                    push!(queue, length(states))
                end
            end
        end
    end

    ns = length(states)
    Q = zeros(Float64, ns, ns)
    dQ_β = zeros(Float64, ns, ns)
    dQ_γ = zeros(Float64, ns, ns)

    for (idx, st) in enumerate(states)
        inf_sum = 0.0
        rec_sum = 0.0
        for i in 1:N
            st[i] == 0 || continue
            lam = 0.0
            @inbounds for j in 1:N
                if st[j] == 1 && j != i
                    lam += Wf[i, j]
                end
            end
            if lam > 0.0
                nxt = copy(st)
                nxt[i] = 1
                jdx = state_index[nxt]
                Q[idx, jdx] += lam
                dQ_β[idx, jdx] += lam
                inf_sum += lam
            end
        end
        for j in 1:N
            if st[j] == 1 && γf[j] > 0.0
                nxt = copy(st)
                nxt[j] = 2
                jdx = state_index[nxt]
                Q[idx, jdx] += γf[j]
                dQ_γ[idx, jdx] += γf[j]
                rec_sum += γf[j]
            end
        end
        Q[idx, idx] = -(inf_sum + rec_sum)
        dQ_β[idx, idx] = -inf_sum
        dQ_γ[idx, idx] = -rec_sum
    end

    sp_names = [Symbol("node_", i) for i in 1:N]
    return ExactCTMCOracle(states, state_index, Q, Dict(:β_scale => dQ_β, :γ_scale => dQ_γ), 1, sp_names)
end

"""
    ctmc_transient(oracle::ExactCTMCOracle, t::Real; method::Symbol = :expm,
                   tol::Float64 = 1e-14) -> Vector{Float64}

Compute the exact transient state probability vector `p(t) = p(0)' * exp(t * Q)`
using dense matrix exponential (`method = :expm`) or exact uniformization
(`method = :uniformization`) with Poisson tail truncation `< tol`.
"""
function ctmc_transient(oracle::ExactCTMCOracle, t::Real;
                        method::Symbol = :expm,
                        tol::Float64 = 1e-14)::Vector{Float64}
    tf = Float64(t)
    tf >= 0.0 || throw(ArgumentError("t must be >= 0; got $t."))
    n = size(oracle.Q, 1)
    p0 = zeros(Float64, n)
    p0[oracle.initial_index] = 1.0
    tf == 0.0 && return p0

    if method === :expm
        P = exp(tf * oracle.Q)
        p = vec(p0' * P)
        return clamp.(p, 0.0, 1.0)
    elseif method === :uniformization
        q = 0.0
        @inbounds for i in 1:n
            q = max(q, -oracle.Q[i, i])
        end
        q == 0.0 && return p0
        P = Matrix{Float64}(LinearAlgebra.I, n, n) .+ oracle.Q ./ q
        qt = q * tf
        # Right-tail safe Poisson summation using log-weights around mode
        # Compute terms sequentially from k=0 using log-space weight to prevent underflow
        acc = zeros(Float64, n)
        v = copy(p0)
        log_w = -qt
        rem_tail = 1.0
        k = 0
        while rem_tail > tol || k < ceil(Int, qt)
            w = exp(log_w)
            if w > 0.0
                @inbounds for i in 1:n
                    acc[i] += w * v[i]
                end
                rem_tail -= w
            end
            k += 1
            log_w += log(qt) - log(k)
            v = vec(v' * P)
            k > max(100_000, round(Int, 10 * qt + 1000)) && break
        end
        s = sum(acc)
        return s > 0.0 ? acc ./ s : acc
    else
        throw(ArgumentError("Unknown method :$method; expected :expm or :uniformization."))
    end
end

"""
    ctmc_absorption(oracle::ExactCTMCOracle; param::Union{Nothing, Symbol} = nothing)

Compute exact eventual absorption probabilities starting from `oracle.initial_index`
by solving `-Q_TT * B = Q_TA` on the transient/absorbing partition of `oracle.Q`.
If `param` is provided, also computes the exact analytical parameter sensitivity
`dB/dθ = -Q_TT \\ (dQ_TT * B + dQ_TA)`.

Returns `(absorbing_indices, absorbing_states, probs, dprobs)`.
"""
function ctmc_absorption(oracle::ExactCTMCOracle; param::Union{Nothing, Symbol} = nothing)
    Q = oracle.Q
    n = size(Q, 1)
    A = findall(i -> Q[i, i] == 0.0, 1:n)
    isempty(A) && throw(ArgumentError("CTMC has no absorbing states."))
    T = setdiff(1:n, A)

    abs_states = [oracle.states[i] for i in A]
    init_in_A = findfirst(==(oracle.initial_index), A)
    if init_in_A !== nothing
        probs = zeros(Float64, length(A))
        probs[init_in_A] = 1.0
        dprobs = param === nothing ? nothing : zeros(Float64, length(A))
        return (absorbing_indices = A, absorbing_states = abs_states, probs = probs, dprobs = dprobs)
    end

    Q_TT = Q[T, T]
    Q_TA = Q[T, A]
    B = -(Q_TT \ Q_TA)
    t_row = findfirst(==(oracle.initial_index), T)
    probs = clamp.(vec(B[t_row, :]), 0.0, 1.0)

    dprobs = nothing
    if param !== nothing
        haskey(oracle.dQ, param) || throw(ArgumentError("No generator derivative stored for :$param."))
        dQ = oracle.dQ[param]
        dB = -(Q_TT \ (dQ[T, T] * B .+ dQ[T, A]))
        dprobs = vec(dB[t_row, :])
    end

    return (absorbing_indices = A, absorbing_states = abs_states, probs = probs, dprobs = dprobs)
end

"""
    ctmc_sensitivity(oracle::ExactCTMCOracle, t::Real, param::Symbol;
                     f = nothing) -> NamedTuple

Compute exact transient probability sensitivities `∂p(t)/∂θ` via the block matrix
exponential:

```text
[p(t), D_k(t)] = [p(0), 0] * exp(t * [Q  Q_k; 0  Q])
```

If `f` is supplied (either a callable `state::Vector{Int} -> Real` or a vector of
length `length(oracle.states)`), also returns exact `expectation = dot(p(t), fv)`
and `gradient = dot(D_k(t), fv)`.
"""
function ctmc_sensitivity(oracle::ExactCTMCOracle, t::Real, param::Symbol; f = nothing)
    tf = Float64(t)
    tf >= 0.0 || throw(ArgumentError("t must be >= 0; got $t."))
    haskey(oracle.dQ, param) || throw(ArgumentError("No generator derivative stored for :$param; available: $(collect(keys(oracle.dQ)))."))

    Q = oracle.Q
    Qk = oracle.dQ[param]
    n = size(Q, 1)
    M = zeros(Float64, 2n, 2n)
    M[1:n, 1:n] .= Q
    M[1:n, (n + 1):2n] .= Qk
    M[(n + 1):2n, (n + 1):2n] .= Q

    v0 = zeros(Float64, 2n)
    v0[oracle.initial_index] = 1.0
    res = tf == 0.0 ? v0 : vec(v0' * exp(tf * M))
    pmf = clamp.(res[1:n], 0.0, 1.0)
    dpmf = res[(n + 1):2n]

    if f === nothing
        return (pmf = pmf, dpmf = dpmf, expectation = nothing, gradient = nothing)
    end
    fv = f isa AbstractVector ? Float64.(f) : Float64[Float64(f(st)) for st in oracle.states]
    length(fv) == n || throw(ArgumentError("f vector length $(length(fv)) != n_states=$n."))
    return (pmf = pmf, dpmf = dpmf,
            expectation = LinearAlgebra.dot(pmf, fv),
            gradient = LinearAlgebra.dot(dpmf, fv))
end

"""
    ball_final_size_exact(n::Int, m::Int, β::Real, N::Real,
                          dwell::UnivariateDistribution; bits::Int = 512) -> Vector{Float64}

High-precision `BigFloat` Ball (1986) triangular linear system solver returning the
exact final-size PMF `[P(Z = 0), P(Z = 1), ..., P(Z = n)]` for a closed well-mixed
epidemic with `n` initial susceptibles, `m` initial infectives, transmission rate
`β / N`, and arbitrary infectious period distribution `dwell` (exact Laplace
transform for `Exponential`, `Gamma`, `Erlang`, `Dirac`; high-precision numerical
quadrature otherwise).
"""
function ball_final_size_exact(n::Int, m::Int, β::Real, N::Real,
                               dwell::UnivariateDistribution;
                               bits::Int = 512)::Vector{Float64}
    (n >= 0 && m >= 0 && β >= 0 && N > 0) ||
        throw(ArgumentError("Invalid parameters for ball_final_size_exact."))
    return setprecision(BigFloat, bits) do
        βb = BigFloat(β)
        Nb = BigFloat(N)
        ϕ = if dwell isa Exponential
            μb = BigFloat(mean(dwell))
            θ -> inv(one(BigFloat) + θ * μb)
        elseif dwell isa Gamma
            αb = BigFloat(Distributions.shape(dwell))
            scb = BigFloat(Distributions.scale(dwell))
            θ -> (one(BigFloat) + θ * scb)^(-αb)
        elseif dwell isa Erlang
            αb = BigFloat(Distributions.shape(dwell))
            scb = BigFloat(Distributions.scale(dwell))
            θ -> (one(BigFloat) + θ * scb)^(-αb)
        elseif dwell isa Dirac
            vb = BigFloat(dwell.value)
            θ -> exp(-θ * vb)
        else
            θ -> BigFloat(dwell_laplace(dwell, Float64(θ)))
        end

        pz = Vector{BigFloat}(undef, n + 1)
        for l in 0:n
            θ = βb * BigFloat(n - l) / Nb
            ϕθ = ϕ(θ)
            rhs = BigFloat(binomial(BigInt(n), BigInt(l)))
            acc = zero(BigFloat)
            for k in 0:(l - 1)
                acc += BigFloat(binomial(BigInt(n - k), BigInt(l - k))) * pz[k + 1] / (ϕθ^(k + m))
            end
            pz[l + 1] = (rhs - acc) * (ϕθ^(l + m))
        end
        return clamp.(Float64.(pz), 0.0, 1.0)
    end
end
