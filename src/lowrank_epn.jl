# ===========================================================================
# Dynamic Low-Rank / Graphon Mixing, Correlated (A, B) Traits & EPNs
# (Kenah & Miller 2011; Ball et al. 2019; Pang & Pardoux 2023–2025)
# ===========================================================================
#
# Three tightly unified structural modules:
#   1. Dynamic `LowRankContact` & `simulate_lowrank`: exact O(R N log N)
#      continuous-time competing-channel Sellke simulator for dense rank-R
#      separable / activity-driven / SBM / graphon contact matrices.
#   2. Correlated Individual `(A_i, B_i)` Susceptibility–Infectivity Traits:
#      `GaussianCopulaTraits`, `GammaLinearTraits`, `DiscreteTraitMixture`,
#      exact O(N log N) `simulate_correlated_traits` and `final_size_correlated_traits`
#      matching `BivariateTraitLaplace` in the large-N limit.
#   3. Directed Epidemic Percolation Networks (EPNs): `build_epn`,
#      `epn_out_component`, `epn_in_component`, `epn_component_summary`,
#      and `epn_ensemble_stats` directly on `NetworkContact`, `Households`,
#      and `MultiLayer` graphs (preserving exact outgoing dwell correlation).

# ---------------------------------------------------------------------------
# 1. Dynamic Rank-R Separable / Graphon Mixing (LowRankContact)
# ---------------------------------------------------------------------------

"""
    LowRankContact(W_sus::AbstractMatrix{<:Real}, W_inf::AbstractMatrix{<:Real})

Rank-`R` separable contact structure for `N` individuals where the pairwise transmission
rate from infectious node `j` to susceptible node `i` is `∑_{r=1}^R W_sus[i, r] * W_inf[j, r]`.
Enables exact `O(R N log N)` continuous-time Sellke simulation on dense bipartite,
activity-driven, stochastic block, and graphon networks via competing-channel
decomposition `min_{r=1..R} Q_{i,r} / W_sus[i, r] <= H_r(t)`.
"""
struct LowRankContact <: AbstractContactStructure
    N::Int
    R::Int
    W_sus::Matrix{Float64}
    W_inf::Matrix{Float64}
    function LowRankContact(W_sus::AbstractMatrix{<:Real}, W_inf::AbstractMatrix{<:Real})
        N1, R1 = size(W_sus)
        N2, R2 = size(W_inf)
        (N1 == N2 && R1 == R2 && N1 >= 1 && R1 >= 1) ||
            throw(ArgumentError("LowRankContact requires matching (N, R) matrices with N >= 1, R >= 1."))
        Ws = Float64.(W_sus)
        Wi = Float64.(W_inf)
        (all(x -> isfinite(x) && x >= 0.0, Ws) && all(x -> isfinite(x) && x >= 0.0, Wi)) ||
            throw(ArgumentError("LowRankContact loadings must be finite and non-negative."))
        return new(N1, R1, Ws, Wi)
    end
end

"""
    activity_driven_contact(activities::AbstractVector{<:Real}; β = 1.0) -> LowRankContact

Construct a rank-1 separable activity-driven contact model with pairwise hazard
`(β / N) * a_i * a_j`.
"""
function activity_driven_contact(activities::AbstractVector{<:Real}; β::Real = 1.0)::LowRankContact
    a = Float64.(collect(activities))
    N = length(a)
    (N >= 1 && all(x -> isfinite(x) && x >= 0.0, a) && isfinite(Float64(β)) && Float64(β) >= 0.0) ||
        throw(ArgumentError("activity_driven_contact requires non-negative activities and β >= 0."))
    scale = sqrt(Float64(β)) / sqrt(Float64(N))
    W = reshape(scale .* a, N, 1)
    return LowRankContact(W, copy(W))
end

"""
    sbm_lowrank_contact(group_ids::AbstractVector{<:Integer}, B::AbstractMatrix{<:Real}) -> LowRankContact

Construct an exact rank-`G` stochastic block / multi-type graphon `LowRankContact` from
`G × G` non-negative block transmission matrix `B` (where `B[g, h]` is the per-pair rate
from an infective in group `h` to a susceptible in group `g`).
"""
function sbm_lowrank_contact(group_ids::AbstractVector{<:Integer},
                             B::AbstractMatrix{<:Real})::LowRankContact
    N = length(group_ids)
    G1, G2 = size(B)
    (G1 == G2 && G1 >= 1 && N >= 1) ||
        throw(ArgumentError("sbm_lowrank_contact requires square G × G matrix B and non-empty group_ids."))
    Bf = Float64.(B)
    all(x -> isfinite(x) && x >= 0.0, Bf) ||
        throw(ArgumentError("Block matrix B must be finite and non-negative."))
    W_sus = zeros(Float64, N, G1)
    W_inf = zeros(Float64, N, G1)
    for i in 1:N
        g = Int(group_ids[i])
        (1 <= g <= G1) || throw(ArgumentError("group_ids[$i]=$g out of 1:$G1."))
        W_inf[i, g] = 1.0
        for h in 1:G1
            W_sus[i, h] = Bf[g, h]
        end
    end
    return LowRankContact(W_sus, W_inf)
end

"""
    LowRankSolution

Output of [`simulate_lowrank`](@ref):
- `t`, `S`, `I`, `R`: trajectory counts at saved time points
- `H`: final cumulative rank-`R` hazard coordinates `H ∈ R^R`
- `final_size`: total secondary infections
- `total_ever_infected`: initial + secondary infections
- `infection_times`: per-node infection time (`Inf` if never infected, `t0` if initially infected)
- `recovery_times`: per-node recovery time (`Inf` if never recovered)
- `mode`: `:channel_exact` (`O(R N log N)`) or `:single_threshold`
- `retcode`: `SciMLBase.ReturnCode.T`
"""
struct LowRankSolution
    t::Vector{Float64}
    S::Vector{Int}
    I::Vector{Int}
    R::Vector{Int}
    H::Vector{Float64}
    final_size::Int
    total_ever_infected::Int
    infection_times::Vector{Float64}
    recovery_times::Vector{Float64}
    mode::Symbol
    retcode::SciMLBase.ReturnCode.T
end

@inline function _lr_safe_prod2(a::Float64, b::Float64)::Float64
    (a == 0.0 || b == 0.0) && return 0.0
    p = a * b
    if isfinite(p) && abs(p) >= floatmin(Float64)
        return p
    end
    ma, ea = frexp(a)
    mb, eb = frexp(b)
    return ldexp(ma * mb, ea + eb)
end

@inline function _lr_safe_prod3(a::Float64, b::Float64, c::Float64)::Float64
    (a == 0.0 || b == 0.0 || c == 0.0) && return 0.0
    ab = a * b
    if isfinite(ab) && abs(ab) >= floatmin(Float64)
        abc = ab * c
        if isfinite(abc) && abs(abc) >= floatmin(Float64)
            return abc
        end
    end
    ma, ea = frexp(a)
    mb, eb = frexp(b)
    mc, ec = frexp(c)
    return ldexp((ma * mb) * mc, ea + eb + ec)
end

@inline function _lr_safe_prod4(a::Float64, b::Float64, c::Float64, d::Float64)::Float64
    (a == 0.0 || b == 0.0 || c == 0.0 || d == 0.0) && return 0.0
    ab = a * b
    if isfinite(ab) && abs(ab) >= floatmin(Float64)
        cd = c * d
        if isfinite(cd) && abs(cd) >= floatmin(Float64)
            abcd = ab * cd
            if isfinite(abcd) && abs(abcd) >= floatmin(Float64)
                return abcd
            end
        end
    end
    ma, ea = frexp(a)
    mb, eb = frexp(b)
    mc, ec = frexp(c)
    md, ed = frexp(d)
    return ldexp((ma * mb) * (mc * md), ea + eb + ec + ed)
end

# Exact binary-exponent column balancing for low-rank factorization W = W_sus * W_inf':
# preserves W identically (zero mantissa rounding!) while preventing intermediate V*τ / Q/W_sus overflow.
function _balance_lowrank_factors(W_sus::Matrix{Float64}, W_inf::Matrix{Float64})
    N, R = size(W_sus)
    shifts = zeros(Int, R)
    need_bal = false
    for r in 1:R
        ms = 0.0
        mi = 0.0
        min_s = Inf
        min_i = Inf
        @inbounds for i in 1:N
            ws = W_sus[i, r]
            wi = W_inf[i, r]
            if ws > 0.0
                ws > ms && (ms = ws)
                ws < min_s && (min_s = ws)
            end
            if wi > 0.0
                wi > mi && (mi = wi)
                wi < min_i && (min_i = wi)
            end
        end
        if ms > 0.0 && mi > 0.0 && isfinite(ms) && isfinite(mi)
            sh_raw = div(exponent(mi) - exponent(ms), 2)
            # Clamp shift so NO positive entry in either factor overflows or underflows to 0.0!
            sh_lo = max(-1020 - exponent(min_s), exponent(mi) - 1020)
            sh_hi = min(1020 - exponent(ms), exponent(min_i) + 1020)
            sh = sh_lo <= sh_hi ? clamp(sh_raw, sh_lo, sh_hi) : 0
            if abs(sh) > 64
                shifts[r] = sh
                need_bal = true
            end
        end
    end
    need_bal || return (W_sus, W_inf, shifts)
    Ws_b = similar(W_sus)
    Wi_b = similar(W_inf)
    @inbounds for r in 1:R
        sh = shifts[r]
        if sh == 0
            for i in 1:N
                Ws_b[i, r] = W_sus[i, r]
                Wi_b[i, r] = W_inf[i, r]
            end
        else
            for i in 1:N
                Ws_b[i, r] = ldexp(W_sus[i, r], sh)
                Wi_b[i, r] = ldexp(W_inf[i, r], -sh)
            end
        end
    end
    return (Ws_b, Wi_b, shifts)
end

"""
    simulate_lowrank(lr::LowRankContact, initial_infected::AbstractVector{<:Integer},
                     dwell_dist::UnivariateDistribution, tspan::Tuple{Real, Real};
                     mode = :channel_exact, saveat = nothing,
                     noise = SellkeNoise(1, 1)) -> LowRankSolution

Exact continuous-time Sellke simulation on a rank-`R` separable contact model:
- `mode = :channel_exact` (default): uses the exact competing-channel identity
  `exp(-∑_r w_{ir} H_r) = ∏_r exp(-w_{ir} H_r)`, sorting normalized channel thresholds
  `θ_{i,r} = Q_{i,r} / W_sus[i, r]` once upfront so every infection event takes `O(R)`
  time (total `O(R N log N)` even on fully dense `N × N` graphon networks!).
- `mode = :single_threshold`: tracks a single threshold `Q_i` per node (`w_i' H(t) >= Q_i`),
  giving exact pathwise agreement with `Experimental.lowrank_final_size`.
"""
function simulate_lowrank(lr::LowRankContact,
                          initial_infected::AbstractVector{<:Integer},
                          dwell_dist::UnivariateDistribution,
                          tspan::Tuple{Real, Real};
                          mode::Symbol = :channel_exact,
                          saveat = nothing,
                          noise::AbstractSellkeNoise = SellkeNoise(1, 1))::LowRankSolution
    mode in (:channel_exact, :single_threshold) ||
        throw(ArgumentError("mode must be :channel_exact or :single_threshold; got :$mode."))
    N, R = lr.N, lr.R
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    (isfinite(t0) && isfinite(t1) && t1 >= t0) || throw(ArgumentError("Invalid tspan $tspan."))
    allunique(initial_infected) || throw(ArgumentError("initial_infected contains duplicate indices."))
    W_sus, W_inf, col_shifts = _balance_lowrank_factors(lr.W_sus, lr.W_inf)

    state = zeros(Int8, N)  # 0 = S, 1 = I, 2 = R
    inf_t = fill(Inf, N)
    rec_t = fill(Inf, N)
    rec_heap = DataStructures.BinaryMinHeap{Tuple{Float64, Int}}()
    H = zeros(Float64, R)
    V = zeros(Float64, R)   # active infectious loading sum ∑_{j ∈ I} W_inf[j, r]

    n_init = 0
    for j_raw in initial_infected
        j = Int(j_raw)
        (1 <= j <= N) || throw(ArgumentError("Initial infected index $j out of 1:$N."))
        state[j] = Int8(1)
        inf_t[j] = t0
        n_init += 1
        τ = draw_dwell(noise, dwell_dist, UInt64(j), 0, 1)
        push!(rec_heap, (t0 + τ, j))
        @inbounds for r in 1:R
            V[r] += W_inf[j, r]
        end
    end

    n_S = N - n_init
    n_I = n_init
    n_R = 0
    n_sec = 0

    # Pre-sort per-channel normalized thresholds for O(R N log N) exact simulation
    # Store raw (q, w) sorted by log(q) - log(w) so q / w never overflows to Inf!
    ch_q      = Vector{Vector{Float64}}(undef, R)
    ch_w      = Vector{Vector{Float64}}(undef, R)
    ch_nodes  = Vector{Vector{Int}}(undef, R)
    ch_ptr    = ones(Int, R)
    Q_single  = Float64[]

    if mode === :channel_exact
        for r in 1:R
            pairs = Tuple{Float64, Float64, Float64, Int}[]
            sizehint!(pairs, n_S)
            for i in 1:N
                state[i] == Int8(0) || continue
                w = W_sus[i, r]
                w > 0.0 || continue
                q = draw_exp(noise, LANE_Q_IND, i, r, 1)
                lq = (q > 0.0 && isfinite(q)) ? (log(q) - log(w)) : (q == 0.0 ? -Inf : Inf)
                push!(pairs, (lq, q, w, i))
            end
            sort!(pairs; by = first)
            ch_q[r]     = [p[2] for p in pairs]
            ch_w[r]     = [p[3] for p in pairs]
            ch_nodes[r] = [p[4] for p in pairs]
        end
    else
        Q_single = [draw_exp(noise, LANE_Q_IND, 1, 0, i) for i in 1:N]
    end

    # Drain zero-duration founder recoveries (e.g., Dirac(0.0)) before initial t0 save
    V_peak = copy(V)
    @inline function _recompute_V!()
        fill!(V, 0.0)
        if n_I > 0
            @inbounds for k_act in 1:N
                state[k_act] == Int8(1) || continue
                for r_act in 1:R
                    V[r_act] += W_inf[k_act, r_act]
                end
            end
        end
        copyto!(V_peak, V)
        return nothing
    end
    while !isempty(rec_heap) && first(rec_heap)[1] <= t0
        _, j = pop!(rec_heap)
        if state[j] == Int8(1)
            state[j] = Int8(2)
            rec_t[j] = t0
            n_I -= 1; n_R += 1
            @inbounds for r in 1:R
                V[r] = max(0.0, V[r] - W_inf[j, r])
            end
        end
    end
    if n_I == 0
        fill!(V, 0.0); fill!(V_peak, 0.0)
    elseif any(r -> V_peak[r] > 0.0 && V[r] <= 1e-12 * V_peak[r], 1:R)
        _recompute_V!()
    end

    save_grid = _build_save_grid(saveat, t0, t1)
    ts_out = Float64[]
    S_out = Int[]; I_out = Int[]; R_out = Int[]
    save_idx = 1
    if save_grid === nothing
        push!(ts_out, t0); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
    else
        while save_idx <= length(save_grid) && save_grid[save_idx] <= t0
            push!(ts_out, save_grid[save_idx])
            push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
            save_idx += 1
        end
    end

    t = t0
    while t < t1 && n_I > 0
        t_next_rec = isempty(rec_heap) ? Inf : first(rec_heap)[1]

        # Find earliest infection time under constant active loading vector V
        t_next_inf = Inf
        next_node = 0
        if mode === :channel_exact
            @inbounds for r in 1:R
                vr = V[r]
                vr > 0.0 || continue
                ptr = ch_ptr[r]
                nodes_r = ch_nodes[r]
                q_r = ch_q[r]
                w_r = ch_w[r]
                len_r = length(nodes_r)
                while ptr <= len_r && state[nodes_r[ptr]] != Int8(0)
                    ptr += 1
                end
                ch_ptr[r] = ptr
                if ptr <= len_r
                    qi = q_r[ptr]
                    wi = w_r[ptr]
                    acc_r = _lr_safe_prod2(wi, H[r])
                    q_rem_r = max(0.0, qi - acc_r)
                    dt_r = if q_rem_r == 0.0
                        0.0
                    else
                        rate_r = _lr_safe_prod2(wi, vr)
                        if isfinite(rate_r) && rate_r > 0.0
                            q_rem_r / rate_r
                        else
                            mq, eq = frexp(q_rem_r)
                            mw, ew = frexp(wi)
                            mv, ev = frexp(vr)
                            ldexp(mq / (mw * mv), eq - ew - ev)
                        end
                    end
                    tc = t + dt_r
                    if tc < t_next_inf
                        t_next_inf = tc
                        next_node = nodes_r[ptr]
                    end
                end
            end
        else
            @inbounds for i in 1:N
                state[i] == Int8(0) || continue
                rate_i = 0.0
                acc_i = 0.0
                rate_ov = false
                for r in 1:R
                    w = W_sus[i, r]
                    if w != 0.0
                        vr = V[r]
                        if vr > 0.0
                            tr = w * vr
                            if !isfinite(tr) || abs(tr) < floatmin(Float64)
                                rate_ov = true
                            end
                            rate_i += tr
                        end
                        hr = H[r]
                        if hr > 0.0
                            acc_i += _lr_safe_prod2(w, hr)
                        end
                    end
                end
                q_rem_i = max(0.0, Q_single[i] - acc_i)
                dt_i = if !rate_ov && isfinite(rate_i) && rate_i > 0.0
                    q_rem_i / rate_i
                else
                    e_max = typemin(Int)
                    for r in 1:R
                        w = W_sus[i, r]; vr = V[r]
                        if w > 0.0 && vr > 0.0
                            _, ew = frexp(w); _, ev = frexp(vr)
                            e_term = ew + ev
                            e_term > e_max && (e_max = e_term)
                        end
                    end
                    e_max == typemin(Int) && continue
                    rm_sum = 0.0
                    for r in 1:R
                        w = W_sus[i, r]; vr = V[r]
                        if w > 0.0 && vr > 0.0
                            mw, ew = frexp(w); mv, ev = frexp(vr)
                            rm_sum += ldexp(mw * mv, (ew + ev) - e_max)
                        end
                    end
                    rm_sum > 0.0 || continue
                    if q_rem_i == 0.0
                        0.0
                    else
                        mq, eq = frexp(q_rem_i)
                        ldexp(mq / rm_sum, eq - e_max)
                    end
                end
                tc = t + dt_i
                if tc < t_next_inf
                    t_next_inf = tc
                    next_node = i
                end
            end
        end

        t_ev = min(t_next_rec, t_next_inf)
        if t_ev > t1
            dt_rem = t1 - t
            @inbounds for r in 1:R
                H[r] += V[r] * dt_rem
            end
            t = t1
            break
        end

        # Flush saveat points strictly before t_ev
        if save_grid !== nothing
            while save_idx <= length(save_grid) && save_grid[save_idx] < t_ev
                push!(ts_out, save_grid[save_idx])
                push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
                save_idx += 1
            end
        end

        dt_ev = t_ev - t
        @inbounds for r in 1:R
            H[r] += V[r] * dt_ev
        end
        t = t_ev

        if t_next_inf <= t_next_rec && next_node > 0 && state[next_node] == Int8(0)
            # Infect `next_node` and drain ALL other susceptibles whose thresholds are already attained at (t, H)
            # BEFORE draining tied recoveries at `t`!
            cur_inf = next_node
            while cur_inf > 0 && state[cur_inf] == Int8(0)
                state[cur_inf] = Int8(1)
                inf_t[cur_inf] = t
                n_S -= 1; n_I += 1; n_sec += 1
                τ = draw_dwell(noise, dwell_dist, UInt64(cur_inf), 0, 1)
                push!(rec_heap, (t + τ, cur_inf))
                @inbounds for r in 1:R
                    V[r] += W_inf[cur_inf, r]
                    if V[r] > V_peak[r]
                        V_peak[r] = V[r]
                    end
                end
                if save_grid === nothing
                    push!(ts_out, t); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
                end
                cur_inf = 0
                if n_S > 0
                    if mode === :channel_exact
                        @inbounds for r in 1:R
                            V[r] > 0.0 || continue
                            ptr = ch_ptr[r]
                            nodes_r = ch_nodes[r]
                            q_r = ch_q[r]
                            w_r = ch_w[r]
                            len_r = length(nodes_r)
                            while ptr <= len_r && state[nodes_r[ptr]] != Int8(0)
                                ptr += 1
                            end
                            ch_ptr[r] = ptr
                            if ptr <= len_r && _lr_safe_prod2(w_r[ptr], H[r]) >= q_r[ptr]
                                cur_inf = nodes_r[ptr]
                                break
                            end
                        end
                    else
                        @inbounds for i in 1:N
                            state[i] == Int8(0) || continue
                            acc_i = 0.0
                            has_rate_i = false
                            for r in 1:R
                                w = W_sus[i, r]
                                if w > 0.0
                                    V[r] > 0.0 && (has_rate_i = true)
                                    H[r] > 0.0 && (acc_i += _lr_safe_prod2(w, H[r]))
                                end
                            end
                            if has_rate_i && acc_i >= Q_single[i]
                                cur_inf = i
                                break
                            end
                        end
                    end
                end
            end
            # Drain any simultaneous recoveries whose scheduled timestamp is at or before `t` (never past `t1`)
            rec_fired_tie = false
            while !isempty(rec_heap) && first(rec_heap)[1] <= t
                _, j = pop!(rec_heap)
                if state[j] == Int8(1)
                    state[j] = Int8(2)
                    rec_t[j] = t
                    n_I -= 1; n_R += 1
                    rec_fired_tie = true
                    @inbounds for r in 1:R
                        V[r] = max(0.0, V[r] - W_inf[j, r])
                    end
                end
            end
            if rec_fired_tie
                if n_I == 0
                    fill!(V, 0.0); fill!(V_peak, 0.0)
                elseif any(r -> V_peak[r] > 0.0 && V[r] <= 1e-12 * V_peak[r], 1:R)
                    _recompute_V!()
                end
            end
            if save_grid === nothing
                if rec_fired_tie
                    push!(ts_out, t); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
                end
            else
                while save_idx <= length(save_grid) && save_grid[save_idx] <= t
                    push!(ts_out, save_grid[save_idx])
                    push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
                    save_idx += 1
                end
            end
        else
            # Drain all simultaneous recoveries whose scheduled timestamp is at or before `t`
            while !isempty(rec_heap) && first(rec_heap)[1] <= t
                _, j = pop!(rec_heap)
                if state[j] == Int8(1)
                    state[j] = Int8(2)
                    rec_t[j] = t
                    n_I -= 1; n_R += 1
                    @inbounds for r in 1:R
                        V[r] = max(0.0, V[r] - W_inf[j, r])
                    end
                end
            end
            if n_I == 0
                fill!(V, 0.0); fill!(V_peak, 0.0)
            elseif any(r -> V_peak[r] > 0.0 && V[r] <= 1e-12 * V_peak[r], 1:R)
                _recompute_V!()
            end
            if save_grid === nothing
                push!(ts_out, t); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
            else
                while save_idx <= length(save_grid) && save_grid[save_idx] <= t
                    push!(ts_out, save_grid[save_idx])
                    push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
                    save_idx += 1
                end
            end
        end
    end

    # Flush trailing save points
    if save_grid !== nothing
        while save_idx <= length(save_grid)
            push!(ts_out, save_grid[save_idx])
            push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
            save_idx += 1
        end
    elseif ts_out[end] < t1
        push!(ts_out, t1); push!(S_out, n_S); push!(I_out, n_I); push!(R_out, n_R)
    end

    H_out = Float64[col_shifts[r] == 0 ? H[r] : ldexp(H[r], col_shifts[r]) for r in 1:R]
    return LowRankSolution(ts_out, S_out, I_out, R_out, H_out, n_sec, n_init + n_sec,
                           inf_t, rec_t, mode, SciMLBase.ReturnCode.Success)
end

# ---------------------------------------------------------------------------
# 2. Correlated Individual (A_i, B_i) Susceptibility–Infectivity Traits
# ---------------------------------------------------------------------------

"""
    AbstractCorrelatedTraits

Abstract supertype for joint individual susceptibility–infectivity `(A_i, B_i)`
trait distributions (`GaussianCopulaTraits`, `GammaLinearTraits`, `DiscreteTraitMixture`).
"""
abstract type AbstractCorrelatedTraits end

"""
    GaussianCopulaTraits(sus_dist, inf_dist, ρ::Real)

Joint `(A_i, B_i)` drawn via a bivariate Gaussian copula with correlation `ρ ∈ [-1, 1]`
and arbitrary non-negative marginals `sus_dist` and `inf_dist`.
"""
struct GaussianCopulaTraits{D1<:UnivariateDistribution, D2<:UnivariateDistribution} <: AbstractCorrelatedTraits
    sus_dist::D1
    inf_dist::D2
    ρ::Float64
    function GaussianCopulaTraits(sus_dist::UnivariateDistribution,
                                  inf_dist::UnivariateDistribution, ρ::Real)
        rf = Float64(ρ)
        (isfinite(rf) && -1.0 <= rf <= 1.0) ||
            throw(ArgumentError("GaussianCopulaTraits requires ρ ∈ [-1, 1]; got $ρ."))
        (Float64(Distributions.minimum(sus_dist)) >= 0.0 && Float64(Distributions.minimum(inf_dist)) >= 0.0) ||
            throw(ArgumentError("GaussianCopulaTraits requires non-negative marginal distributions (minimum >= 0)."))
        return new{typeof(sus_dist), typeof(inf_dist)}(sus_dist, inf_dist, rf)
    end
end

"""
    GammaLinearTraits(sus_shape::Real; inf_mean = 1.0, corr = 0.5)

Exact finite-`N` individual-level realization of `BivariateTraitLaplace(; sus_shape, inf_mean, corr)`:
`A_i ~ Gamma(k, 1/k)` and `B_i = inf_mean * ((1 - corr) * U_i + corr * A_i)` where
`U_i ~ Gamma(k, 1/k)` is independent of `A_i`. Here `corr ∈ [0, 1]` is the convex mixing
weight `ρ` (with exact conditional mean `E[B_i | A_i] = inf_mean * (1 - ρ + ρ * A_i)`,
`E[A_i B_i] = inf_mean * (1 + ρ / k)`, and Pearson correlation `ρ / √(ρ² + (1 - ρ)²)`).
"""
struct GammaLinearTraits <: AbstractCorrelatedTraits
    sus_shape::Float64
    inf_mean::Float64
    corr::Float64
    function GammaLinearTraits(sus_shape::Real; inf_mean::Real = 1.0, corr::Real = 0.5)
        k, b, r = Float64(sus_shape), Float64(inf_mean), Float64(corr)
        (isfinite(k) && k > 0.0 && isfinite(b) && b > 0.0 && isfinite(r) && 0.0 <= r <= 1.0) ||
            throw(ArgumentError("GammaLinearTraits requires sus_shape > 0, inf_mean > 0, corr ∈ [0, 1]."))
        return new(k, b, r)
    end
end

"""
    DiscreteTraitMixture(probs, sus_vals, inf_vals)

Discrete `K`-type individual trait mixture (exact finite-`N` counterpart of
`BivariateTraitLaplace(probs, sus_vals, inf_vals)`).
"""
struct DiscreteTraitMixture <: AbstractCorrelatedTraits
    probs::Vector{Float64}
    sus_vals::Vector{Float64}
    inf_vals::Vector{Float64}
    function DiscreteTraitMixture(probs::AbstractVector{<:Real},
                                  sus_vals::AbstractVector{<:Real},
                                  inf_vals::AbstractVector{<:Real})
        length(probs) == length(sus_vals) == length(inf_vals) && !isempty(probs) ||
            throw(ArgumentError("DiscreteTraitMixture requires equal-length non-empty vectors."))
        ps_raw = Float64.(probs); as = Float64.(sus_vals); bs = Float64.(inf_vals)
        (all(x -> isfinite(x) && x >= 0.0, as) && all(x -> isfinite(x) && x >= 0.0, bs)) ||
            throw(ArgumentError("DiscreteTraitMixture trait values must be finite and non-negative."))
        ps = _normalize_weights_safe(ps_raw)
        return new(ps, as, bs)
    end
end

@inline function _norm_invcdf(u::Float64)::Float64
    return -1.4142135623730951 * SpecialFunctions.erfcinv(2.0 * u)
end

"""
    draw_correlated_traits(traits::AbstractCorrelatedTraits, N::Integer;
                           noise = SellkeNoise(1, 1))

Draw `N` paired `(A_i, B_i)` susceptibility–infectivity traits deterministically from
`noise` (`LANE_HET_SUS`, `LANE_HET_INF`). Returns `(A, B, emp_corr, emp_eab)`.
"""
function draw_correlated_traits(traits::AbstractCorrelatedTraits, N::Integer;
                                noise::AbstractSellkeNoise = SellkeNoise(1, 1))
    Nf = Int(N)
    Nf >= 1 || throw(ArgumentError("N must be >= 1."))
    A = Vector{Float64}(undef, Nf)
    B = Vector{Float64}(undef, Nf)
    if traits isa GaussianCopulaTraits
        ρ = traits.ρ
        s_orth = sqrt(max(0.0, 1.0 - ρ * ρ))
        for i in 1:Nf
            u1 = draw_uniform(noise, LANE_HET_SUS, i, 0, 1)
            u2 = draw_uniform(noise, LANE_HET_INF, i, 0, 1)
            z1 = _norm_invcdf(u1)
            z2 = ρ * z1 + s_orth * _norm_invcdf(u2)
            v2 = clamp(_std_norm_cdf(z2), nextfloat(0.0), prevfloat(1.0))
            A[i] = max(0.0, _safe_quantile(traits.sus_dist, u1))
            B[i] = max(0.0, _safe_quantile(traits.inf_dist, v2))
        end
    elseif traits isa GammaLinearTraits
        d_g = Gamma(traits.sus_shape, 1.0 / traits.sus_shape)
        ρ = traits.corr
        bm = traits.inf_mean
        for i in 1:Nf
            ai = draw_from_dist(noise, LANE_HET_SUS, d_g, i, 0, 1)
            ui = draw_from_dist(noise, LANE_HET_INF, d_g, i, 0, 1)
            A[i] = ai
            B[i] = bm * ((1.0 - ρ) * ui + ρ * ai)
        end
    elseif traits isa DiscreteTraitMixture
        for i in 1:Nf
            u = draw_uniform(noise, LANE_HET_SUS, i, 0, 1)
            acc = 0.0
            idx = length(traits.probs)
            for k in eachindex(traits.probs)
                acc += traits.probs[k]
                if u <= acc
                    idx = k
                    break
                end
            end
            A[i] = traits.sus_vals[idx]
            B[i] = traits.inf_vals[idx]
        end
    end
    max_a_abs = maximum(abs, A)
    max_b_abs = maximum(abs, B)
    ma = max_a_abs > 0.0 ? (sum(a / max_a_abs for a in A) / Nf) * max_a_abs : 0.0
    mb = max_b_abs > 0.0 ? (sum(b / max_b_abs for b in B) / Nf) * max_b_abs : 0.0
    max_da = Nf > 1 ? maximum(abs(a - ma) for a in A) : 0.0
    max_db = Nf > 1 ? maximum(abs(b - mb) for b in B) : 0.0
    corr = if Nf > 1 && max_da > 0.0 && max_db > 0.0
        va_s = sum(((a - ma) / max_da)^2 for a in A)
        vb_s = sum(((b - mb) / max_db)^2 for b in B)
        cov_s = sum(((A[i] - ma) / max_da) * ((B[i] - mb) / max_db) for i in 1:Nf)
        (va_s > 0.0 && vb_s > 0.0) ? clamp(cov_s / sqrt(va_s * vb_s), -1.0, 1.0) : 0.0
    else
        0.0
    end
    inv_Nf = 1.0 / Float64(Nf)
    eab = sum(_lr_safe_prod3(A[i], B[i], inv_Nf) for i in 1:Nf)
    return (A = A, B = B, emp_corr = corr, emp_eab = eab)
end

"""
    final_size_correlated_traits(traits::AbstractCorrelatedTraits,
                                 S0::Integer, I0::Integer, β::Real,
                                 dwell_dist::UnivariateDistribution;
                                 N = S0 + I0, noise = SellkeNoise(1, 1))

Exact `O(N log N)` time-free Sellke final size under correlated `(A_i, B_i)` traits:
susceptible `i` has effective threshold `Q_i / A_i`; each infected individual `j`
adds `(β / N) * B_j * τ_j` to scalar cumulative hazard `H`.
"""
function final_size_correlated_traits(traits::AbstractCorrelatedTraits,
                                      S0::Integer, I0::Integer, β::Real,
                                      dwell_dist::UnivariateDistribution;
                                      N::Real = S0 + I0,
                                      noise::AbstractSellkeNoise = SellkeNoise(1, 1))
    s0, i0 = Int(S0), Int(I0)
    (s0 >= 0 && i0 >= 0) || throw(ArgumentError("S0 and I0 must be >= 0; got S0=$s0, I0=$i0."))
    N_tot = s0 + i0
    Nf = Float64(N)
    βf = Float64(β)
    (isfinite(Nf) && Nf > 0.0) || throw(ArgumentError("N must be finite and > 0; got $N."))
    (isfinite(βf) && βf >= 0.0) || throw(ArgumentError("β must be finite and >= 0; got $β."))
    if N_tot == 0
        return (final_size = 0, attack_rate = 0.0, total_hazard = 0.0,
                A = Float64[], B = Float64[], emp_corr = 0.0, emp_eab = 0.0,
                infected_mask = BitVector())
    end
    tr = draw_correlated_traits(traits, N_tot; noise = noise)
    A, B = tr.A, tr.B

    # Sort susceptible effective thresholds by log(Q_i) - log(A_i) once in O(S0 log S0)
    # without overflowing Q_i / A_i; uses sub_id = 1 to match rank-1 simulate_lowrank!
    sus_pairs = Tuple{Float64, Float64, Float64, Int}[]
    sizehint!(sus_pairs, s0)
    for i in 1:s0
        q = draw_exp(noise, LANE_Q_IND, i, 1, 1)
        ai = A[i]
        if ai > 0.0
            key = q > 0.0 ? (log(q) - log(ai)) : -Inf
            push!(sus_pairs, (key, q, ai, i))
        end
    end
    sort!(sus_pairs; by = first)

    H = 0.0
    for k in 1:i0
        j = s0 + k
        τ = draw_dwell(noise, dwell_dist, UInt64(j), 0, 1)
        if βf > 0.0 && B[j] > 0.0 && τ > 0.0
            H += _lr_safe_prod4(βf, 1.0 / Nf, B[j], τ)
        end
    end

    infected = falses(N_tot)
    for j in (s0 + 1):N_tot
        infected[j] = true
    end
    z = 0
    ptr = 1
    n_sus_pos = length(sus_pairs)
    while ptr <= n_sus_pos
        _, qi, ai, i = sus_pairs[ptr]
        (isinf(H) || _lr_safe_prod2(ai, H) >= qi) || break
        infected[i] = true
        z += 1
        τ = draw_dwell(noise, dwell_dist, UInt64(i), 0, 1)
        if βf > 0.0 && B[i] > 0.0 && τ > 0.0
            H += _lr_safe_prod4(βf, 1.0 / Nf, B[i], τ)
        end
        ptr += 1
    end
    return (final_size = z, attack_rate = z / max(1, s0), total_hazard = H,
            A = A, B = B, emp_corr = tr.emp_corr, emp_eab = tr.emp_eab,
            infected_mask = infected)
end

"""
    simulate_correlated_traits(traits::AbstractCorrelatedTraits,
                               S0::Integer, I0::Integer, β::Real,
                               dwell_dist::UnivariateDistribution,
                               tspan::Tuple{Real, Real};
                               N = S0 + I0, saveat = nothing,
                               noise = SellkeNoise(1, 1)) -> LowRankSolution

Exact `O(N log N)` continuous-time Sellke simulation under correlated `(A_i, B_i)` traits,
realized as a rank-1 `LowRankContact` (`W_sus[i, 1] = A_i`, `W_inf[j, 1] = (β / N) * B_j`).
"""
function simulate_correlated_traits(traits::AbstractCorrelatedTraits,
                                    S0::Integer, I0::Integer, β::Real,
                                    dwell_dist::UnivariateDistribution,
                                    tspan::Tuple{Real, Real};
                                    N::Real = S0 + I0,
                                    saveat = nothing,
                                    noise::AbstractSellkeNoise = SellkeNoise(1, 1))::LowRankSolution
    s0, i0 = Int(S0), Int(I0)
    (s0 >= 0 && i0 >= 0) || throw(ArgumentError("S0 and I0 must be >= 0; got S0=$s0, I0=$i0."))
    N_tot = s0 + i0
    Nf = Float64(N)
    βf = Float64(β)
    (isfinite(Nf) && Nf > 0.0) || throw(ArgumentError("N must be finite and > 0; got $N."))
    (isfinite(βf) && βf >= 0.0) || throw(ArgumentError("β must be finite and >= 0; got $β."))
    N_tot >= 1 || throw(ArgumentError("simulate_correlated_traits requires S0 + I0 >= 1; got S0=$s0, I0=$i0."))
    tr = draw_correlated_traits(traits, N_tot; noise = noise)
    # Balance binary exponent of (β / N) across W_sus and W_inf to avoid intermediate overflow/underflow
    W_sus = Matrix{Float64}(undef, N_tot, 1)
    W_inf = Matrix{Float64}(undef, N_tot, 1)
    k_sus = 0
    if βf == 0.0
        @inbounds for i in 1:N_tot
            W_sus[i, 1] = tr.A[i]
            W_inf[i, 1] = 0.0
        end
    else
        mβ, eβ = frexp(βf)
        mN, eN = frexp(Nf)
        m_ratio = mβ / mN
        e_ratio = eβ - eN
        max_a = maximum(tr.A)
        max_b = maximum(tr.B)
        ea_max = max_a > 0.0 ? exponent(max_a) : 0
        eb_max = max_b > 0.0 ? exponent(max_b) : 0
        # Choose shift `k` on W_sus and `e_ratio - k` on W_inf so both maxima stay near exponent 0
        k_ideal = fld(e_ratio + eb_max - ea_max, 2)
        k_lo = max(-1020 - ea_max, e_ratio + eb_max - 1020)
        k_hi = min(1020 - ea_max, e_ratio + eb_max + 1020)
        k_sus = k_lo <= k_hi ? clamp(k_ideal, k_lo, k_hi) : clamp(k_ideal, -1020 - ea_max, 1020 - ea_max)
        k_inf = e_ratio - k_sus
        @inbounds for i in 1:N_tot
            W_sus[i, 1] = ldexp(tr.A[i], k_sus)
            W_inf[i, 1] = ldexp(tr.B[i], k_inf) * m_ratio
        end
    end
    lr = LowRankContact(W_sus, W_inf)
    init_inf = collect((s0 + 1):N_tot)
    sol = simulate_lowrank(lr, init_inf, dwell_dist, tspan;
                           mode = :channel_exact, saveat = saveat, noise = noise)
    if k_sus != 0
        # Restore cumulative hazard H to unshifted units W_inf[j, 1] = (β / N) * B_j
        sol.H .= ldexp.(sol.H, k_sus)
    end
    return sol
end

# ---------------------------------------------------------------------------
# 3. Directed Epidemic Percolation Networks (EPNs — Kenah & Miller 2011)
# ---------------------------------------------------------------------------

"""
    EpidemicPercolationNetwork

Directed Epidemic Percolation Network (Kenah & Miller 2011) capturing the **exact**
final-size and invasion-probability graph structure of a stochastic epidemic on a
contact network with arbitrary non-exponential infectious periods `τ_j ~ dwell_dist`:
directed edge `j -> i` is present iff `w_{ji} * τ_j >= E_{j -> i} ~ Exp(1)`
(preserving exact outgoing-edge correlation induced by random `τ_j`!).
Stored in compact CSR forward (`out_*`) and reverse (`in_*`) adjacency arrays.
"""
struct EpidemicPercolationNetwork
    N::Int
    n_edges::Int
    out_ptr::Vector{Int}
    out_nbr::Vector{Int}
    in_ptr::Vector{Int}
    in_nbr::Vector{Int}
    dwells::Vector{Float64}
end

function Base.show(io::IO, epn::EpidemicPercolationNetwork)
    print(io, "EpidemicPercolationNetwork(N=$(epn.N), directed_edges=$(epn.n_edges), mean_out_deg=$(round(epn.n_edges / max(1, epn.N); digits=2)))")
end

function _build_csr_from_directed(N::Int, src::Vector{Int}, dst::Vector{Int},
                                  dwells::Vector{Float64})::EpidemicPercolationNetwork
    # Deduplicate parallel directed edges (e.g., local + global edges in Households EPN)
    seen = Set{UInt64}()
    sizehint!(seen, length(src))
    u_src = Int[]
    u_dst = Int[]
    sizehint!(u_src, length(src))
    sizehint!(u_dst, length(dst))
    @inbounds for e in eachindex(src)
        u = src[e]; v = dst[e]
        key = (UInt64(u) << 32) | UInt64(v)
        if !(key in seen)
            push!(seen, key)
            push!(u_src, u)
            push!(u_dst, v)
        end
    end
    m = length(u_src)
    out_cnt = zeros(Int, N)
    in_cnt = zeros(Int, N)
    @inbounds for e in 1:m
        out_cnt[u_src[e]] += 1
        in_cnt[u_dst[e]] += 1
    end
    out_ptr = Vector{Int}(undef, N + 1)
    in_ptr = Vector{Int}(undef, N + 1)
    out_ptr[1] = 1
    in_ptr[1] = 1
    for i in 1:N
        out_ptr[i + 1] = out_ptr[i] + out_cnt[i]
        in_ptr[i + 1] = in_ptr[i] + in_cnt[i]
    end
    out_nbr = Vector{Int}(undef, m)
    in_nbr = Vector{Int}(undef, m)
    oc = copy(out_ptr)
    ic = copy(in_ptr)
    @inbounds for e in 1:m
        u = u_src[e]; v = u_dst[e]
        out_nbr[oc[u]] = v; oc[u] += 1
        in_nbr[ic[v]] = u; ic[v] += 1
    end
    return EpidemicPercolationNetwork(N, m, out_ptr, out_nbr, in_ptr, in_nbr, dwells)
end

"""
    build_epn(contact::NetworkContact, dwell_dist::UnivariateDistribution;
              β = 1.0, noise = SellkeNoise(1, 1)) -> EpidemicPercolationNetwork

    build_epn(contact::Households, dwell_dist::UnivariateDistribution;
              β_local = 1.0, β_global = 1.0, noise = SellkeNoise(1, 1)) -> EpidemicPercolationNetwork

    build_epn(contact::MultiLayer, dwell_dist::UnivariateDistribution;
              β = 1.0, noise = SellkeNoise(1, 1)) -> EpidemicPercolationNetwork

Build an exact directed Epidemic Percolation Network (Kenah & Miller 2011) from a
`NetworkContact`, `Households`, or `MultiLayer` contact structure and infectious period
`dwell_dist`.
"""
function build_epn(contact::NetworkContact, dwell_dist::UnivariateDistribution;
                   β::Real = 1.0,
                   noise::AbstractSellkeNoise = SellkeNoise(1, 1))::EpidemicPercolationNetwork
    N = contact.N
    βf = Float64(β)
    (isfinite(βf) && βf >= 0.0) || throw(ArgumentError("β must be finite and >= 0."))
    dwells = [draw_dwell(noise, dwell_dist, UInt64(j), 0, 1) for j in 1:N]
    src = Int[]
    dst = Int[]
    for j in 1:N
        τ_j = dwells[j]
        for (i, w_raw) in contact.out_neighbors[j]
            (βf > 0.0 && w_raw > 0.0) || continue
            # Directed edge j -> i transmitted iff β * w_raw * τ_j >= E_{j->i}
            e_thresh = draw_exp(noise, LANE_Q_IND, pack_entity_id(0, j), i, 1)
            if _lr_safe_prod3(βf, w_raw, τ_j) >= e_thresh
                push!(src, j)
                push!(dst, i)
            end
        end
    end
    return _build_csr_from_directed(N, src, dst, dwells)
end

function build_epn(contact::Households, dwell_dist::UnivariateDistribution;
                   β_local::Real = 1.0, β_global::Real = 1.0,
                   noise::AbstractSellkeNoise = SellkeNoise(1, 1))::EpidemicPercolationNetwork
    N = contact.N
    bl_arg = Float64(β_local)
    bg_arg = Float64(β_global)
    (isfinite(bl_arg) && bl_arg >= 0.0) || throw(ArgumentError("β_local must be finite and >= 0."))
    (isfinite(bg_arg) && bg_arg >= 0.0) || throw(ArgumentError("β_global must be finite and >= 0."))
    has_local = bl_arg > 0.0 && contact.β_local > 0.0
    has_global = bg_arg > 0.0 && contact.β_global > 0.0
    dwells = [draw_dwell(noise, dwell_dist, UInt64(j), 0, 1) for j in 1:N]
    src = Int[]
    dst = Int[]
    # Local household clique edges
    if has_local
        for members in contact.members
            mh = length(members)
            mh <= 1 && continue
            inv_denom = contact.freq_dep_local ? (1.0 / Float64(mh)) : 1.0
            for a in 1:mh, b in 1:mh
                a == b && continue
                j = members[a]; i = members[b]
                e_thresh = draw_exp(noise, LANE_Q_IND, pack_entity_id(1, j), i, 1)
                if _lr_safe_prod4(bl_arg, contact.β_local, inv_denom, dwells[j]) >= e_thresh
                    push!(src, j); push!(dst, i)
                end
            end
        end
    end
    # Global well-mixed edges (exact Poisson-thinned sampling in O(N + E_global) when global rate > 0!)
    if has_global
        inv_N = 1.0 / Float64(N)
        for j in 1:N
            rate_j = _lr_safe_prod4(bg_arg, contact.β_global, inv_N, dwells[j])
            rate_j > 0.0 || continue
            p_edge = -expm1(-rate_j)
            if N <= 500
                for i in 1:N
                    i == j && continue
                    u = draw_uniform(noise, LANE_Q_IND, pack_entity_id(2, j), i, 1)
                    if u < p_edge
                        push!(src, j); push!(dst, i)
                    end
                end
            else
                # Geometric jump sampling in O(E[deg]) for large N
                log1mp = -rate_j
                step_k = 1
                i = 0
                while true
                    u = draw_uniform(noise, LANE_Q_IND, pack_entity_id(2, j), step_k, 1)
                    step_k += 1
                    skip_f = log(u) / log1mp
                    (!isfinite(skip_f) || skip_f >= Float64(N - i)) && break
                    skip = floor(Int, skip_f)
                    i += skip + 1
                    i > N && break
                    i == j && continue
                    push!(src, j); push!(dst, i)
                end
            end
        end
    end
    return _build_csr_from_directed(N, src, dst, dwells)
end

function build_epn(contact::MultiLayer, dwell_dist::UnivariateDistribution;
                   β::Real = 1.0,
                   noise::AbstractSellkeNoise = SellkeNoise(1, 1))::EpidemicPercolationNetwork
    net = _multilayer_to_network(contact; include_global = true)
    return build_epn(net, dwell_dist; β = β, noise = noise)
end

function _bfs_reachable(N::Int, ptr::Vector{Int}, nbr::Vector{Int},
                        seeds::AbstractVector{<:Integer})::Vector{Int}
    visited = falses(N)
    queue = Int[]
    sizehint!(queue, min(N, max(16, length(seeds) * 4)))
    for s_raw in seeds
        s = Int(s_raw)
        (1 <= s <= N) || throw(ArgumentError("Seed node $s out of 1:$N."))
        if !visited[s]
            visited[s] = true
            push!(queue, s)
        end
    end
    head = 1
    while head <= length(queue)
        u = @inbounds queue[head]
        head += 1
        @inbounds for idx in ptr[u]:(ptr[u + 1] - 1)
            v = nbr[idx]
            if !visited[v]
                visited[v] = true
                push!(queue, v)
            end
        end
    end
    return queue
end

"""
    epn_out_component(epn::EpidemicPercolationNetwork, seeds) -> Vector{Int}

Exact set of nodes reachable from `seeds` along directed transmission edges of `epn`
(exact final-size outbreak set when epidemic starts at `seeds`).
"""
epn_out_component(epn::EpidemicPercolationNetwork, seed::Integer) =
    _bfs_reachable(epn.N, epn.out_ptr, epn.out_nbr, Int[Int(seed)])
epn_out_component(epn::EpidemicPercolationNetwork, seeds::AbstractVector{<:Integer}) =
    _bfs_reachable(epn.N, epn.out_ptr, epn.out_nbr, seeds)

"""
    epn_in_component(epn::EpidemicPercolationNetwork, target) -> Vector{Int}

Exact set of index nodes from which a directed transmission path reaches `target`
(vulnerability / invasion domain of `target`).
"""
epn_in_component(epn::EpidemicPercolationNetwork, target::Integer) =
    _bfs_reachable(epn.N, epn.in_ptr, epn.in_nbr, Int[Int(target)])
epn_in_component(epn::EpidemicPercolationNetwork, targets::AbstractVector{<:Integer}) =
    _bfs_reachable(epn.N, epn.in_ptr, epn.in_nbr, targets)

"""
    epn_component_summary(epn::EpidemicPercolationNetwork; major_threshold = 0.1)

Compute exact out-component sizes (outbreak size if node `i` is index case) and
in-component sizes (vulnerability of node `i`) for every node `i = 1..N`.
Returns `(out_sizes, in_sizes, invasion_prob, mean_major_size, max_out_size, max_in_size)`.
"""
function epn_component_summary(epn::EpidemicPercolationNetwork; major_threshold::Real = 0.1)
    N = epn.N
    out_sizes = Vector{Int}(undef, N)
    in_sizes = Vector{Int}(undef, N)
    for i in 1:N
        out_sizes[i] = length(epn_out_component(epn, i))
        in_sizes[i] = length(epn_in_component(epn, i))
    end
    cut = max(2, ceil(Int, Float64(major_threshold) * N))
    major_outs = [s for s in out_sizes if s >= cut]
    inv_prob = length(major_outs) / N
    mean_maj = isempty(major_outs) ? 0.0 : (sum(major_outs) / length(major_outs)) / N
    return (out_sizes = out_sizes, in_sizes = in_sizes,
            invasion_prob = inv_prob, mean_major_size = mean_maj,
            max_out_size = maximum(out_sizes), max_in_size = maximum(in_sizes))
end

"""
    epn_ensemble_stats(contact, dwell_dist; n_replicates = 100, major_threshold = 0.1,
                       seed = 1, kwargs...)

Monte Carlo ensemble of exact directed EPNs across `n_replicates` `SellkeNoise` seeds,
estimating invasion probability, conditional major-outbreak attack rate, and per-node
mean outbreak risk (`node_outbreak_risk`) and vulnerability (`node_vulnerability`).
"""
function epn_ensemble_stats(contact, dwell_dist::UnivariateDistribution;
                            n_replicates::Integer = 100,
                            major_threshold::Real = 0.1,
                            seed::Integer = 1,
                            kwargs...)
    M = Int(n_replicates)
    M >= 1 || throw(ArgumentError("n_replicates must be >= 1."))
    N = contact.N
    inv_probs = Vector{Float64}(undef, M)
    sum_major_weighted = 0.0
    sum_inv_prob = 0.0
    node_risk = zeros(Float64, N)
    node_vuln = zeros(Float64, N)
    for rep in 1:M
        epn = build_epn(contact, dwell_dist; noise = SellkeNoise(seed, rep), kwargs...)
        sm = epn_component_summary(epn; major_threshold = major_threshold)
        inv_probs[rep] = sm.invasion_prob
        if sm.invasion_prob > 0.0
            sum_major_weighted += sm.invasion_prob * sm.mean_major_size
            sum_inv_prob += sm.invasion_prob
        end
        @inbounds for i in 1:N
            node_risk[i] += sm.out_sizes[i] / N
            node_vuln[i] += sm.in_sizes[i] / N
        end
    end
    node_risk ./= M
    node_vuln ./= M
    mean_inv = sum(inv_probs) / M
    se_inv = M > 1 ? sqrt(sum((x - mean_inv)^2 for x in inv_probs) / (M * (M - 1))) : 0.0
    # Exact seed-weighted conditional major outbreak size E[p_g * m_g] / E[p_g]
    mean_maj = sum_inv_prob > 0.0 ? (sum_major_weighted / sum_inv_prob) : 0.0
    return (invasion_prob = mean_inv, invasion_se = se_inv,
            mean_major_attack = mean_maj,
            node_outbreak_risk = node_risk,
            node_vulnerability = node_vuln,
            n_replicates = M)
end
