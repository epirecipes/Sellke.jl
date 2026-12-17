# ===========================================================================
# Exact Small-Population Finite-State CTMC Oracles & Block-Exponential Sensitivities
# (Ball 1986; Van Loan 1978; uniformization)
# ===========================================================================

"""
    ExactCTMCOracle

Independent finite-state continuous-time Markov chain (CTMC) oracle storing:
- `states::Vector{Vector{Int}}`: reachable discrete states (count vectors or node-state vectors)
- `state_index::Dict{Vector{Int}, Int}`: inverse lookup `state => row_index`
- `Q::Matrix{Float64}`: dense CTMC infinitesimal generator in row-vector convention (`Q[i, j] >= 0` for `i != j`, row sums 0)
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
                isfinite(rate) || throw(ArgumentError("build_ctmc_oracle: non-finite transition rate $rate for reaction #$r in state $st."))
                Q[i, j] += rate
                row_sum += rate
            end
        end
        isfinite(row_sum) || throw(ArgumentError("build_ctmc_oracle: non-finite generator row sum $row_sum in state $st."))
        Q[i, i] = -row_sum
    end
    return Q
end

@inline function _is_rx_substrate_feasible(u::Vector{Int}, rx::AdaptedReaction)::Bool
    @inbounds for (si, c) in rx.substrates
        u[si] < c && return false
    end
    @inbounds for (si, c) in rx.catalysts
        u[si] < c && return false
    end
    return true
end

function _prob_pvec(prob::SellkeProblem)::Vector{Float64}
    ad = prob.report.structural.adapted
    pdict = resolve_parameters(ad, prob.p)
    return Float64[pdict[p] for p in ad.parameters]
end

function _is_pure_markov(prob::SellkeProblem)::Bool
    ad = prob.report.structural.adapted
    if !ad.is_autonomous || any(rx -> rx.time_dependent, ad.reactions) ||
       _has_problem_flow(prob) || _has_problem_interventions(prob) ||
       _has_infectivity_kernels(ad) || _has_susceptibility_kernels(ad)
        return false
    end
    sus_dists, inf_dists = _get_cached_het_dists(prob.report)
    if any(!isnothing, sus_dists) || any(!isnothing, inf_dists)
        return false
    end
    auto_specs = compile_autonomous_exits(prob.report)
    isempty(_compile_driven_thresholds(prob.report)) || return false
    sc = prob.report.structural
    for (u_idx, sp) in auto_specs
        (sp.policy === :markov || sp.policy === :absorbing) || return false
        kept = Set{Int}(sp.rx_idxs)
        for r_idx in eachindex(ad.reactions)
            sc.reaction_sources[r_idx] == u_idx || continue
            r_idx in kept && continue
            cat_r = Base.@lock _SYMBOLICS_LOCK begin
                _extract_const_float(Symbolics.substitute(sc.per_capita_hazards[r_idx], prob.report.param_values))
            end
            (cat_r !== nothing && cat_r == 0.0) || return false
        end
        if sp.policy === :markov
            for k in eachindex(sp.rx_idxs)
                cat_r = Base.@lock _SYMBOLICS_LOCK begin
                    _extract_const_float(Symbolics.substitute(sc.per_capita_hazards[sp.rx_idxs[k]], prob.report.param_values))
                end
                exp_r = sp.rates[k]
                (cat_r !== nothing && (exp_r > 0.0 ? isapprox(cat_r, exp_r; rtol = 1e-6, atol = 0.0) : cat_r == 0.0)) || return false
            end
        end
    end
    return true
end

"""
    build_ctmc_oracle(prob::SellkeProblem; max_states::Int = 5000,
                      params = nothing, fd_eps::Float64 = 1e-6) -> ExactCTMCOracle

Independently enumerate the finite reachable state space of a small autonomous
Markovian `SellkeProblem` via BFS directly from its stoichiometry and stochastic
propensities (never invoking any Sellke solver backend), build the dense CTMC
generator `Q`, and compute exact analytical generator parameter derivatives `dQ[param]`
for all (or selected `params`) parameters. The `fd_eps` keyword is accepted for API
compatibility and ignored.
"""
function build_ctmc_oracle(prob::SellkeProblem;
                           max_states::Int = 5000,
                           params = nothing,
                           fd_eps::Float64 = 1e-6)
    ad = prob.report.structural.adapted
    if !ad.is_autonomous || any(rx -> rx.time_dependent, ad.reactions)
        throw(ArgumentError("`build_ctmc_oracle` requires an autonomous Markovian model."))
    end
    if _has_problem_flow(prob) || _has_problem_interventions(prob) ||
       _has_infectivity_kernels(ad) || _has_susceptibility_kernels(ad)
        throw(ArgumentError("`build_ctmc_oracle` does not support `@flow`, `@interventions`, `@infectivity`, or `@susceptibility`."))
    end
    if !_is_pure_markov(prob)
        throw(ArgumentError("`build_ctmc_oracle` applies to pure homogeneous Markovian CTMC models (no non-exponential passage times or heterogeneity)."))
    end

    rgf!, has_params = _get_param_propensity_rgf(ad)
    pvec = _prob_pvec(prob)
    net_stoich = _dense_net_stoich(ad)
    n_sp = length(ad.species_names)
    n_rx = length(ad.reactions)

    pnames = ad.parameter_names
    target_params = params === nothing ? pnames : Symbol[Symbol(p) for p in params]
    target_pidxs = Int[]
    for psym in target_params
        pidx = findfirst(==(psym), pnames)
        pidx === nothing && throw(ArgumentError("Parameter :$psym not found in model parameters $(pnames)."))
        push!(target_pidxs, pidx)
    end

    # Compile symbolic parameter propensity derivatives upfront so BFS enumerates
    # boundary-reachable states for both positive (e.g. β = 0+) and negative (e.g. 1 - θ at θ = 1-)
    # boundary derivatives.
    deriv_rgfs = [_compile_param_propensity_deriv_rgf(ad, pidx) for pidx in target_pidxs]

    u0 = Int.(prob.u0)
    states = Vector{Vector{Int}}([copy(u0)])
    state_index = Dict{Vector{Int}, Int}(copy(u0) => 1)
    queue = Vector{Int}([1])
    head = 1
    rates = zeros(Float64, n_rx)
    drates = zeros(Float64, n_rx)
    active_edge = falses(n_rx)
    u_float = zeros(Float64, n_sp)

    while head <= length(queue)
        idx = queue[head]
        head += 1
        st = states[idx]
        @inbounds for k in 1:n_sp
            u_float[k] = Float64(st[k])
        end
        _eval_prop_pvec!(rgf!, has_params, rates, u_float, pvec, 0.0)
        @inbounds for r in 1:n_rx
            active_edge[r] = rates[r] > 0.0
        end
        for df! in deriv_rgfs
            df!(drates, u_float, pvec, 0.0)
            @inbounds for r in 1:n_rx
                if !active_edge[r] && drates[r] != 0.0 && _is_rx_substrate_feasible(st, ad.reactions[r])
                    active_edge[r] = true
                end
            end
        end
        for r in 1:n_rx
            active_edge[r] || continue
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

    # Exact symbolic generator derivative matrices ∂Q / ∂θ_k (boundary-exact at both θ = 0+ and upper boundaries)
    n_st = length(states)
    dQ = Dict{Symbol, Matrix{Float64}}()
    u_next = similar(u0)
    for (ti, psym) in enumerate(target_params)
        deriv_rgf! = deriv_rgfs[ti]
        dQ_mat = zeros(Float64, n_st, n_st)
        for i in 1:n_st
            st = states[i]
            @inbounds for k in 1:n_sp
                u_float[k] = Float64(st[k])
            end
            _eval_prop_pvec!(rgf!, has_params, rates, u_float, pvec, 0.0)
            deriv_rgf!(drates, u_float, pvec, 0.0)
            row_sum = 0.0
            for r in 1:n_rx
                dr = drates[r]
                (dr != 0.0 && (rates[r] > 0.0 || _is_rx_substrate_feasible(st, ad.reactions[r]))) || continue
                ns = net_stoich[r]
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
                j = get(state_index, u_next, 0)
                if j > 0 && j != i
                    isfinite(dr) || throw(ArgumentError("build_ctmc_oracle: non-finite generator derivative $dr for :$psym reaction #$r in state $st."))
                    dQ_mat[i, j] += dr
                    row_sum += dr
                end
            end
            isfinite(row_sum) || throw(ArgumentError("build_ctmc_oracle: non-finite generator derivative row sum $row_sum for :$psym in state $st."))
            dQ_mat[i, i] = -row_sum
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
    max_states >= 1 || throw(ArgumentError("max_states must be >= 1; got $max_states."))
    Wf = Float64.(W)
    γf = Float64.(γ)
    all(w -> isfinite(w) && w >= 0.0, Wf) ||
        throw(ArgumentError("build_network_sir_ctmc_oracle requires finite non-negative contact matrix W."))
    all(g -> isfinite(g) && g >= 0.0, γf) ||
        throw(ArgumentError("build_network_sir_ctmc_oracle requires finite non-negative recovery rates γ."))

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
        row_tot = inf_sum + rec_sum
        (isfinite(inf_sum) && isfinite(rec_sum) && isfinite(row_tot)) ||
            throw(ArgumentError("build_network_sir_ctmc_oracle: total outgoing rate overflowed Float64 at state $st (inf_sum=$inf_sum, rec_sum=$rec_sum)."))
        Q[idx, idx] = -row_tot
        dQ_β[idx, idx] = -inf_sum
        dQ_γ[idx, idx] = -rec_sum
    end

    sp_names = [Symbol("node_", i) for i in 1:N]
    return ExactCTMCOracle(states, state_index, Q, Dict(:β_scale => dQ_β, :γ_scale => dQ_γ), 1, sp_names)
end

# R25-M45 / R26-H9 / R26-L8 / R27-H5: High-precision scaling-and-squaring BigFloat matrix exponential fallback
# for stiff CTMC generators and block-triangular CTMC sensitivity matrices [Q Qk; 0 Q].
function _expm_row_bigfloat(A::Matrix{Float64}, t::Float64, init_idx::Int;
                            bits::Int = 256, rebuild_diag::Bool = false,
                            block_n::Int = 0)::Vector{Float64}
    n = size(A, 1)
    cur_bits = bits
    while true
        row = setprecision(BigFloat, cur_bits) do
            B = BigFloat(t) .* BigFloat.(A)
            if block_n > 0 && n == 2 * block_n
                m = block_n
                for i in 1:m
                    rs_q = zero(BigFloat)
                    rs_qk = zero(BigFloat)
                    for j in 1:m
                        j == i && continue
                        rs_q += B[i, j]
                        rs_qk += B[i, m + j]
                    end
                    B[i, i] = -rs_q
                    B[i, m + i] = -rs_qk
                    B[m + i, m + i] = -rs_q
                end
            elseif rebuild_diag
                for i in 1:n
                    rs = zero(BigFloat)
                    for j in 1:n
                        j == i && continue
                        rs += B[i, j]
                    end
                    B[i, i] = -rs
                end
            end
            norm1 = zero(BigFloat)
            for j in 1:n
                cs = zero(BigFloat)
                for i in 1:n
                    cs += abs(B[i, j])
                end
                cs > norm1 && (norm1 = cs)
            end
            s = norm1 > BigFloat(0.25) ? max(0, exponent(norm1) + 3) : 0
            S = s > 0 ? ldexp.(B, -s) : B
            E = Matrix{BigFloat}(LinearAlgebra.I, n, n)
            term = copy(E)
            eps_bf = eps(BigFloat)
            for k in 1:128
                term = (term * S) ./ BigFloat(k)
                E .+= term
                max_t = maximum(abs, term)
                max_t <= eps_bf && break
            end
            for _ in 1:s
                E = E * E
            end
            return Float64[Float64(E[init_idx, j]) for j in 1:n]
        end
        ok = if block_n > 0 && n == 2 * block_n
            m = block_n
            all(isfinite, row) && minimum(view(row, 1:m)) >= -1e-6 &&
            abs(sum(view(row, 1:m)) - 1.0) <= 1e-6 &&
            abs(sum(view(row, (m + 1):2m))) <= 1e-5
        elseif rebuild_diag
            all(isfinite, row) && minimum(row) >= -1e-6 && abs(sum(row) - 1.0) <= 1e-6
        else
            true
        end
        if ok || cur_bits >= 2048
            return row
        end
        cur_bits *= 2
    end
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
    (isfinite(tf) && tf >= 0.0) || throw(ArgumentError("t must be finite and >= 0; got $t."))
    n = size(oracle.Q, 1)
    p0 = zeros(Float64, n)
    p0[oracle.initial_index] = 1.0
    tf == 0.0 && return p0

    if method === :expm
        B = tf * oracle.Q
        p = if all(isfinite, B)
            P = exp(B)
            vec(p0' * P)
        else
            fill(NaN, n)
        end
        if any(x -> !isfinite(x), p) || minimum(p) < -1e-6 || abs(sum(p) - 1.0) > 1e-6
            p = _expm_row_bigfloat(oracle.Q, tf, oracle.initial_index; bits = 256, rebuild_diag = true)
        end
        return clamp.(p, 0.0, 1.0)
    elseif method === :uniformization
        q = 0.0
        @inbounds for i in 1:n
            q = max(q, -oracle.Q[i, i])
        end
        q == 0.0 && return p0
        P = Matrix{Float64}(LinearAlgebra.I, n, n) .+ oracle.Q ./ q
        qt = q * tf
        if !isfinite(qt) || qt > 1e7
            throw(ArgumentError("ctmc_transient(..., method = :uniformization): stiffness parameter q * t = $qt is too large for uniformization; use method = :expm instead."))
        end
        # Right-tail safe Poisson summation using log-weights around mode
        # Compute terms sequentially from k=0 using log-space weight to prevent underflow
        acc = zeros(Float64, n)
        v = copy(p0)
        log_w = -qt
        sum_w = 0.0
        k = 0
        k_mode = ceil(Int, qt)
        while (1.0 - sum_w) > tol || k < k_mode
            w = exp(log_w)
            if w > 0.0
                @inbounds for i in 1:n
                    acc[i] += w * v[i]
                end
                sum_w += w
            end
            # Certified geometric tail bound for k > qt: Σ_{j>=k+1} w_j <= w * (qt/(k+1)) / (1 - qt/(k+1))
            if k > k_mode
                ratio = qt / (k + 1)
                if w == 0.0 || (ratio < 1.0 && (w * ratio / (1.0 - ratio)) <= tol)
                    break
                end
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
        dprobs = nothing
        if param !== nothing
            haskey(oracle.dQ, param) || throw(ArgumentError("No generator derivative stored for :$param."))
            dQ = oracle.dQ[param]
            if any(!iszero, @view dQ[oracle.initial_index, :])
                throw(DomainError(param, "Initial state is absorbing at the evaluation point while ∂Q/∂$param has nonzero exit rate; absorption probabilities are non-differentiable at this parameter boundary."))
            end
            dprobs = zeros(Float64, length(A))
        end
        return (absorbing_indices = A, absorbing_states = abs_states, probs = probs, dprobs = dprobs)
    end

    # Identify transient states that can actually reach absorbing set A (reverse BFS from A);
    # states inside closed recurrent classes cannot reach A (absorption probability = 0) and
    # would otherwise make Q[T, T] singular.
    can_reach_A = falses(n)
    rev_adj = [Int[] for _ in 1:n]
    @inbounds for j in 1:n, i in 1:n
        if i != j && Q[i, j] > 0.0
            push!(rev_adj[j], i)
        end
    end
    bfs_q = copy(A)
    for a in A
        can_reach_A[a] = true
    end
    q_head = 1
    while q_head <= length(bfs_q)
        v = bfs_q[q_head]
        q_head += 1
        for u in rev_adj[v]
            if !can_reach_A[u]
                can_reach_A[u] = true
                push!(bfs_q, u)
            end
        end
    end
    if !can_reach_A[oracle.initial_index]
        probs = zeros(Float64, length(A))
        dprobs = nothing
        if param !== nothing
            haskey(oracle.dQ, param) || throw(ArgumentError("No generator derivative stored for :$param."))
            dQ = oracle.dQ[param]
            # Check if initial closed class has boundary-opening derivative into A-reaching states
            for i in 1:n
                can_reach_A[i] && continue
                for j in 1:n
                    if can_reach_A[j] && dQ[i, j] != 0.0
                        throw(DomainError(param, "Closed recurrent class has nonzero exit derivative in ∂Q/∂$param; absorption probabilities are non-differentiable at this parameter boundary."))
                    end
                end
            end
            dprobs = zeros(Float64, length(A))
        end
        return (absorbing_indices = A, absorbing_states = abs_states, probs = probs, dprobs = dprobs)
    end
    T = Int[i for i in 1:n if can_reach_A[i] && Q[i, i] != 0.0]

    Q_TT = Q[T, T]
    Q_TA = Q[T, A]
    B = -(Q_TT \ Q_TA)
    t_row = findfirst(==(oracle.initial_index), T)
    probs = clamp.(vec(B[t_row, :]), 0.0, 1.0)

    dprobs = nothing
    if param !== nothing
        haskey(oracle.dQ, param) || throw(ArgumentError("No generator derivative stored for :$param."))
        dQ = oracle.dQ[param]
        for (a_pos, a_idx) in enumerate(A)
            if (probs[a_pos] > 0.0 || any(!iszero, @view dQ[T, a_idx])) && any(!iszero, @view dQ[a_idx, :])
                throw(DomainError(param, "Reachable absorbing state $(oracle.states[a_idx]) has nonzero exit derivative in ∂Q/∂$param; absorption probabilities are non-differentiable at this parameter boundary."))
            end
        end
        for i in 1:n
            can_reach_A[i] && continue
            for j in 1:n
                if can_reach_A[j] && dQ[i, j] != 0.0
                    throw(DomainError(param, "Closed recurrent class has nonzero exit derivative in ∂Q/∂$param; absorption probabilities are non-differentiable at this parameter boundary."))
                end
            end
        end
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
    (isfinite(tf) && tf >= 0.0) || throw(ArgumentError("t must be finite and >= 0; got $t."))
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
    res = if tf == 0.0
        v0
    else
        BM = tf * M
        all(isfinite, BM) ? vec(v0' * exp(BM)) : fill(NaN, 2n)
    end
    if tf > 0.0 && (any(x -> !isfinite(x), res) ||
                    minimum(view(res, 1:n)) < -1e-6 ||
                    abs(sum(view(res, 1:n)) - 1.0) > 1e-6 ||
                    abs(sum(view(res, (n + 1):2n))) > 1e-5)
        res = _expm_row_bigfloat(M, tf, oracle.initial_index; bits = 256, block_n = n)
    end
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

function _ball_laplace_bigfloat(dwell::UnivariateDistribution)
    # Unwrap redundant Truncated / Censored wrappers before dispatch
    if dwell isa Distributions.Truncated
        lo = _bound_lo(dwell.lower)
        hi = _bound_hi(dwell.upper)
        umin = try Float64(Distributions.minimum(dwell.untruncated)) catch; -Inf end
        umax = try Float64(Distributions.maximum(dwell.untruncated)) catch; Inf end
        if lo <= umin && hi >= umax
            return _ball_laplace_bigfloat(dwell.untruncated)
        end
    elseif dwell isa Distributions.Censored
        lo = _bound_lo(dwell.lower)
        hi = _bound_hi(dwell.upper)
        umin = try Float64(Distributions.minimum(dwell.uncensored)) catch; -Inf end
        umax = try Float64(Distributions.maximum(dwell.uncensored)) catch; Inf end
        if lo <= umin && hi >= umax
            return _ball_laplace_bigfloat(dwell.uncensored)
        end
    end
    if dwell isa Exponential
        μb = BigFloat(Distributions.scale(dwell))
        return (θ -> (θ == zero(BigFloat) ? one(BigFloat) : (isinf(μb) ? zero(BigFloat) : inv(one(BigFloat) + θ * μb))), true)
    elseif dwell isa Gamma || dwell isa Erlang
        αb = BigFloat(Distributions.shape(dwell))
        scb = BigFloat(Distributions.scale(dwell))
        return (θ -> (θ == zero(BigFloat) ? one(BigFloat) : (isinf(scb) ? zero(BigFloat) : (one(BigFloat) + θ * scb)^(-αb))), true)
    elseif dwell isa Dirac
        vb = BigFloat(dwell.value)
        return (θ -> (θ == zero(BigFloat) ? one(BigFloat) : (isinf(vb) ? zero(BigFloat) : exp(-θ * vb))), true)
    elseif dwell isa LogNormal && Float64(dwell.σ) == 0.0
        vb = exp(BigFloat(dwell.μ))
        return (θ -> (θ == zero(BigFloat) ? one(BigFloat) : (isinf(vb) ? zero(BigFloat) : exp(-θ * vb))), true)
    elseif dwell isa InverseGaussian
        μb = BigFloat(Distributions.mean(dwell))
        λb = BigFloat(Distributions.shape(dwell))
        return (θ -> (θ == zero(BigFloat) ? one(BigFloat) :
                      exp(-BigFloat(2) * μb * θ / (one(BigFloat) + sqrt(one(BigFloat) + BigFloat(2) * μb * μb * θ / λb)))), true)
    elseif dwell isa DiscreteNonParametric
        xsb = BigFloat.(Distributions.support(dwell))
        psb = BigFloat.(Distributions.probs(dwell))
        return (θ -> sum(psb[i] * (θ == zero(BigFloat) ? one(BigFloat) : (isinf(xsb[i]) ? zero(BigFloat) : exp(-θ * xsb[i]))) for i in eachindex(xsb)), true)
    elseif dwell isa Poisson
        λb = BigFloat(Distributions.rate(dwell))
        return (θ -> exp(λb * expm1(-θ)), true)
    elseif dwell isa Binomial
        nb = Int(Distributions.ntrials(dwell))
        pb = BigFloat(Distributions.succprob(dwell))
        return (θ -> (one(BigFloat) - pb + pb * exp(-θ))^nb, true)
    elseif dwell isa Geometric
        pb = BigFloat(Distributions.succprob(dwell))
        qb = one(BigFloat) - pb
        return (θ -> pb / (pb + qb * (-expm1(-θ))), true)
    elseif dwell isa NegativeBinomial
        rb = BigFloat(Distributions.params(dwell)[1])
        pb = BigFloat(Distributions.succprob(dwell))
        qb = one(BigFloat) - pb
        return (θ -> (pb / (pb + qb * (-expm1(-θ))))^rb, true)
    elseif dwell isa Distributions.LocationScale
        μb = BigFloat(dwell.μ)
        σb = BigFloat(dwell.σ)
        if σb == zero(BigFloat)
            return (θ -> (θ == zero(BigFloat) ? one(BigFloat) : exp(-θ * μb)), true)
        end
        ρ = dwell.ρ
        if ρ isa Dirac
            vb = μb + σb * BigFloat(ρ.value)
            return (θ -> (θ == zero(BigFloat) ? one(BigFloat) : exp(-θ * vb)), true)
        elseif ρ isa Binomial
            nb_int, pb_raw = Distributions.params(ρ)
            nb_int == 0 && return (θ -> (θ == zero(BigFloat) ? one(BigFloat) : exp(-θ * μb)), true)
            pb = BigFloat(pb_raw)
            qb = one(BigFloat) - pb
            μ_per = μb / BigFloat(nb_int)
            return (θ -> (θ == zero(BigFloat) ? one(BigFloat) :
                          (qb * exp(-θ * μ_per) + pb * exp(-θ * (μ_per + σb)))^nb_int), true)
        elseif ρ isa DiscreteNonParametric
            xsb = [μb + σb * BigFloat(x) for x in Distributions.support(ρ)]
            psb = BigFloat.(Distributions.probs(ρ))
            return (θ -> (θ == zero(BigFloat) ? one(BigFloat) :
                          sum(psb[i] * exp(-θ * xsb[i]) for i in eachindex(psb) if psb[i] > zero(BigFloat))), true)
        elseif ρ isa Distributions.MixtureModel
            psb = BigFloat.(Distributions.probs(ρ))
            subs = [_ball_laplace_bigfloat(Distributions.LocationScale(dwell.μ, dwell.σ, c; check_args = false)) for c in Distributions.components(ρ)]
            all_ex = all(last, subs)
            return (θ -> sum(psb[i] * subs[i][1](θ) for i in eachindex(psb) if psb[i] > zero(BigFloat)), all_ex)
        end
        sub_ϕ, sub_exact = _ball_laplace_bigfloat(ρ)
        if !sub_exact
            return (θ -> BigFloat(dwell_laplace(dwell, Float64(θ))), false)
        end
        return (θ -> (θ == zero(BigFloat) ? one(BigFloat) : exp(-θ * μb) * sub_ϕ(θ * σb)), true)
    elseif dwell isa Distributions.MixtureModel
        psb = BigFloat.(Distributions.probs(dwell))
        subs = [_ball_laplace_bigfloat(c) for c in Distributions.components(dwell)]
        all_ex = all(last, subs)
        return (θ -> sum(psb[i] * subs[i][1](θ) for i in eachindex(psb) if psb[i] > zero(BigFloat)), all_ex)
    else
        return (θ -> BigFloat(dwell_laplace(dwell, Float64(θ))), false)
    end
end

"""
    ball_final_size_exact(n::Int, m::Int, β::Real, N::Real,
                          dwell::UnivariateDistribution; bits::Int = 512) -> Vector{Float64}

High-precision `BigFloat` Ball (1986) triangular linear system solver returning the
exact final-size PMF `[P(Z = 0), P(Z = 1), ..., P(Z = n)]` for a closed well-mixed
epidemic with `n` initial susceptibles, `m` initial infectives, transmission rate
`β / N`, and arbitrary infectious period distribution `dwell` (exact `BigFloat` Laplace
transform for `Exponential`, `Gamma`, `Erlang`, `Dirac`, `InverseGaussian`,
`DiscreteNonParametric`, `Poisson`, `Binomial`, `Geometric`, `NegativeBinomial`, and
mixtures/affine transforms thereof; `Float64` numerical quadrature fallback supported up
to `n <= 25`).
"""
function ball_final_size_exact(n::Int, m::Int, β::Real, N::Real,
                               dwell::UnivariateDistribution;
                               bits::Int = 512)::Vector{Float64}
    (n >= 0 && m >= 0 && β >= 0 && N > 0) ||
        throw(ArgumentError("Invalid parameters for ball_final_size_exact."))
    if n == 0
        return [1.0]
    end
    if m == 0 || β == 0
        p0 = zeros(Float64, n + 1)
        p0[1] = 1.0
        return p0
    end
    # R25-M46 / R26-L9: Auto-increase BigFloat precision based on n * (-log2_prob) + n so tiny probabilities never cancel
    eff_bits = bits
    if n >= 1
        μ_est = _dist_mean_safe(dwell)
        μ_scale = (isfinite(μ_est) && μ_est > 0.0) ? μ_est : 1.0
        log2_prob = (log(Float64(β)) + log(μ_scale) - log(Float64(N))) / log(2.0)
        if isfinite(log2_prob) && log2_prob < 0.0
            eff_bits = max(bits, min(4096, ceil(Int, min(Float64(n) * (-log2_prob), 2048.0)) + 256 + n))
        end
    end
    return setprecision(BigFloat, eff_bits) do
        βb = BigFloat(β)
        Nb = BigFloat(N)
        ϕ, is_exact_bf = _ball_laplace_bigfloat(dwell)
        if !is_exact_bf && n > 25
            throw(ArgumentError("ball_final_size_exact: Float64 quadrature fallback for `$(typeof(dwell))` cannot maintain BigFloat precision in Ball's ill-conditioned triangular recurrence for n=$n (> 25); use a distribution with an exact BigFloat Laplace transform (Exponential, Gamma, Erlang, Dirac, InverseGaussian, DiscreteNonParametric, Poisson, Binomial, Geometric, NegativeBinomial, or mixtures/affine transforms thereof)."))
        end

        # Division-free triangular recurrence:
        #   p_l = C(n, l) * ϕ(θ_l)^(l + m) - ∑_{k=0}^{l-1} C(n - k, l - k) * p_k * ϕ(θ_l)^(l - k)
        # All exponents (l + m >= 1, l - k >= 1) are strictly positive, so ϕ(θ_l) == 0
        # (e.g. Dirac(Inf), Exponential(Inf)) is handled cleanly without 0/0 or division by 0!
        pz = Vector{BigFloat}(undef, n + 1)
        for l in 0:n
            θ = βb * BigFloat(n - l) / Nb
            ϕθ = ϕ(θ)
            rhs = BigFloat(binomial(BigInt(n), BigInt(l))) * (ϕθ^(l + m))
            acc = zero(BigFloat)
            for k in 0:(l - 1)
                acc += BigFloat(binomial(BigInt(n - k), BigInt(l - k))) * pz[k + 1] * (ϕθ^(l - k))
            end
            pz[l + 1] = rhs - acc
        end
        p_raw = Float64.(pz)
        s_raw = sum(p_raw)
        if any(x -> !isfinite(x) || x < -1e-6, p_raw) || abs(s_raw - 1.0) > 1e-4
            throw(ErrorException("ball_final_size_exact numerical instability (sum=$s_raw, min=$(minimum(p_raw))) for n=$n, dwell=$(typeof(dwell)); increase `bits` or use a distribution with exact BigFloat Laplace transform."))
        end
        return clamp.(p_raw, 0.0, 1.0)
    end
end
