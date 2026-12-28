# ===========================================================================
# S4: Action-Indexed Discrete Oracles, Incidence-Augmented Kernels,
#     Bellman Transition-Reward Moments & Catalyst Discrete Model Moments
#     (ADR-012)
# ===========================================================================

# ---------------------------------------------------------------------------
# Internal helpers (kept above public docstrings)
# ---------------------------------------------------------------------------

function _s4_parse_action_spec(spec)
    if spec isa NamedTuple
        (haskey(spec, :β) && haskey(spec, :γ)) ||
            throw(ArgumentError("Action specification NamedTuple must contain fields `:β` and `:γ`; got $(keys(spec))."))
        return (Float64(spec.β), Float64(spec.γ))
    elseif spec isa Tuple && length(spec) == 2
        return (Float64(spec[1]), Float64(spec[2]))
    else
        throw(ArgumentError("Action specification must be `(β = ..., γ = ...)` or `(β, γ)`; got `$(typeof(spec))`."))
    end
end

function _s4_check_common_oracles(oracles::AbstractVector{ExactDiscreteOracle})
    isempty(oracles) && return nothing
    ref = oracles[1]
    n_ref = length(ref.states)
    (length(ref.state_index) == n_ref && 1 <= ref.initial_index <= n_ref) ||
        throw(ArgumentError("Invalid reference ExactDiscreteOracle metadata (state_index / initial_index mismatch)."))
    for (idx, st) in enumerate(ref.states)
        get(ref.state_index, st, 0) == idx ||
            throw(ArgumentError("Inconsistent state_index in reference ExactDiscreteOracle at state $st."))
    end
    for k in 2:length(oracles)
        o = oracles[k]
        (o.states == ref.states && o.state_index == ref.state_index && o.initial_index == ref.initial_index) ||
            throw(ArgumentError("All ExactDiscreteOracles in a schedule must share identical states, state_index, and initial_index (mismatch at step $k)."))
    end
    return ref
end

function _s4_eval_terminal_reward(terminal_reward, states::Vector{Tuple{Int, Int, Int}})::Vector{Float64}
    n = length(states)
    if terminal_reward === nothing
        return zeros(Float64, n)
    elseif terminal_reward isa AbstractVector
        length(terminal_reward) == n ||
            throw(ArgumentError("terminal_reward vector length $(length(terminal_reward)) != n_states ($n)."))
        v = Float64.(terminal_reward)
        all(isfinite, v) || throw(ArgumentError("terminal_reward entries must be finite."))
        return v
    else
        st1 = states[1]
        use_tuple = applicable(terminal_reward, st1)
        v = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            st = states[i]
            val = Float64(use_tuple ? terminal_reward(st) : terminal_reward(st...))
            isfinite(val) || throw(ArgumentError("terminal_reward returned non-finite value $val at state $st."))
            v[i] = val
        end
        return v
    end
end

function _s4_validate_active_reward_matrix!(R::Matrix{Float64}, P::Matrix{Float64},
                                            dP::Union{Nothing, Matrix{Float64}}, k::Int)
    n = size(R, 1)
    @inbounds for i in 1:n, j in 1:n
        active = P[i, j] != 0.0 || (dP !== nothing && dP[i, j] != 0.0)
        if active && !isfinite(R[i, j])
            throw(ArgumentError("step_reward matrix has non-finite value $(R[i, j]) on active transition ($i -> $j) at step $k."))
        end
    end
    return R
end

function _s4_step_reward_matrix(step_reward, k::Int,
                                oracle::ExactDiscreteOracle,
                                dP::Union{Nothing, Matrix{Float64}})::Matrix{Float64}
    n = length(oracle.states)
    P = oracle.P
    if step_reward === nothing
        return zeros(Float64, n, n)
    elseif step_reward isa AbstractMatrix
        size(step_reward) == (n, n) ||
            throw(ArgumentError("step_reward matrix size $(size(step_reward)) != ($n, $n)."))
        R = Float64.(step_reward)
        return _s4_validate_active_reward_matrix!(R, P, dP, k)
    elseif step_reward isa AbstractVector{<:AbstractMatrix}
        R = Float64.(step_reward[k])
        size(R) == (n, n) ||
            throw(ArgumentError("step_reward[$k] matrix size $(size(R)) != ($n, $n)."))
        return _s4_validate_active_reward_matrix!(R, P, dP, k)
    else
        st1 = oracle.states[1]
        has_5 = applicable(step_reward, k, st1, st1, 0, 0)
        has_3 = !has_5 && applicable(step_reward, k, st1, st1)
        has_2 = !has_5 && !has_3 && applicable(step_reward, st1, st1)
        (has_5 || has_3 || has_2) ||
            throw(ArgumentError("step_reward callable must accept `(k, st_prev, st_next, c, d)`, `(k, st_prev, st_next)`, or `(st_prev, st_next)`."))
        R = zeros(Float64, n, n)
        states = oracle.states
        @inbounds for i in 1:n
            si = states[i]
            for j in 1:n
                active = P[i, j] != 0.0 || (dP !== nothing && dP[i, j] != 0.0)
                active || continue
                sj = states[j]
                val = if has_5
                    c = si[1] - sj[1]
                    d = sj[3] - si[3]
                    Float64(step_reward(k, si, sj, c, d))
                elseif has_3
                    Float64(step_reward(k, si, sj))
                else
                    Float64(step_reward(si, sj))
                end
                isfinite(val) || throw(ArgumentError("step_reward returned non-finite value $val at step $k transition $si -> $sj."))
                R[i, j] = val
            end
        end
        return R
    end
end

function _s4_validate_param_weights(param_weights, K::Int)::Vector{Float64}
    if param_weights === nothing
        return ones(Float64, K)
    end
    length(param_weights) == K ||
        throw(ArgumentError("param_weights length $(length(param_weights)) must equal schedule length $K."))
    w = Float64.(collect(param_weights))
    all(isfinite, w) || throw(ArgumentError("param_weights must be finite."))
    return w
end

function _s4_eval_augmented_func(f, states::Vector{Tuple{Int, Int, Int, Int}})::Vector{Float64}
    n = length(states)
    if f isa AbstractVector
        length(f) == n || throw(ArgumentError("f length $(length(f)) != n_states ($n)."))
        fv = Float64.(f)
        all(isfinite, fv) || throw(ArgumentError("f vector entries must be finite."))
        return fv
    end
    st1 = states[1]
    use_tuple = applicable(f, st1)
    fv = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        st = states[i]
        val = Float64(use_tuple ? f(st) : f(st...))
        isfinite(val) || throw(ArgumentError("f returned non-finite value $val at state $st."))
        fv[i] = val
    end
    return fv
end

function _s4_validate_init_dist(init_dist::AbstractVector{<:Real}, n::Int)::Vector{Float64}
    length(init_dist) == n || throw(ArgumentError("init_dist length $(length(init_dist)) != $n."))
    v = Float64.(collect(init_dist))
    all(x -> isfinite(x) && x >= 0.0, v) ||
        throw(ArgumentError("init_dist entries must be finite and >= 0."))
    s = sum(v)
    abs(s - 1.0) <= 1e-9 ||
        throw(ArgumentError("init_dist must sum to 1 (within 1e-9); got $s."))
    return v
end

function _s4_validate_init_ddist(init_ddist::AbstractVector{<:Real}, n::Int)::Vector{Float64}
    length(init_ddist) == n || throw(ArgumentError("init_ddist length $(length(init_ddist)) != $n."))
    v = Float64.(collect(init_ddist))
    all(isfinite, v) || throw(ArgumentError("init_ddist entries must be finite."))
    s = sum(v)
    abs(s) <= 1e-9 ||
        throw(ArgumentError("init_ddist entries must sum to 0 (within 1e-9); got $s."))
    return v
end

# Closed-form / early-exit augmented state count BEFORE allocating vectors/dicts (G11 / G26)
function _s4_count_augmented_states(S0::Int, I0::Int, mode::Symbol, max_states::Int)::Int128
    limit = Int128(max_states)
    if mode === :epoch
        s0 = Int128(S0)
        i0 = Int128(I0)
        # ∑_{m=0}^{S0} (m + 1)(m + I0 + 1) = (S0 + 1)(S0 + 2)(2 S0 + 3 I0 + 3) ÷ 6
        return (s0 + 1) * (s0 + 2) * (2 * s0 + 3 * i0 + 3) ÷ 6
    else
        # :step reachable states: 0 <= c <= min(S0 - s, i)
        total = Int128(0)
        for s in 0:S0
            m = Int128(S0 - s)
            imax = Int128(S0 + I0 - s)
            # For i in 0:m, count is (i + 1); for i in (m+1):imax, count is (m + 1)
            if imax <= m
                total += (imax + 1) * (imax + 2) ÷ 2
            else
                total += (m + 1) * (m + 2) ÷ 2 + (imax - m) * (m + 1)
            end
            total > limit && return total
        end
        return total
    end
end

# Extract exact memoryless autonomous per-reaction rates directly from CompiledAutonomousExit (G02)
function _s4_extract_auto_rates(spec::CompiledAutonomousExit, sp_name::Symbol,
                                hazard_mode::Symbol)::Dict{Int, Float64}
    rates_map = Dict{Int, Float64}()
    spec.policy === :absorbing && return rates_map
    spec.has_time_dep &&
        throw(ArgumentError("discrete_model_moments requires autonomous time-homogeneous exits on species `:$sp_name`."))

    if spec.policy === :markov
        for (j, r_idx) in enumerate(spec.rx_idxs)
            r_val = Float64(spec.rates[j])
            (isfinite(r_val) && r_val >= 0.0) ||
                throw(DomainError(r_val, "discrete_model_moments: invalid autonomous rate $r_val on species `:$sp_name`."))
            rates_map[r_idx] = r_val
        end
        return rates_map
    elseif spec.policy === :competing
        hazard_mode === :probability &&
            throw(ArgumentError("discrete_model_moments(hazard_mode=:probability): explicit competing passage distributions on species `:$sp_name` are not supported in probability mode."))
        for (j, r_idx) in enumerate(spec.rx_idxs)
            d = spec.dists[j]
            d isa Distributions.Exponential ||
                throw(ArgumentError("discrete_model_moments requires memoryless Exponential exits; found `$(typeof(d))` on species `:$sp_name`."))
            θ = Float64(Distributions.scale(d))
            (isfinite(θ) && θ > 0.0) ||
                throw(DomainError(θ, "discrete_model_moments: invalid Exponential scale $θ on species `:$sp_name`."))
            rates_map[r_idx] = 1.0 / θ
        end
        return rates_map
    elseif spec.policy === :branching || spec.policy === :composite
        hazard_mode === :probability &&
            throw(ArgumentError("discrete_model_moments(hazard_mode=:probability): `@branch` passage specifications on species `:$sp_name` are not supported in probability mode."))
        # A branching mixture of Exponentials is memoryless IFF all positive-probability branches share the same scale θ
        ref_scale = nothing
        for (kb, r_idx) in enumerate(spec.branch_rx_idxs)
            p_b = Float64(spec.branch_probs[kb])
            d = spec.branch_dists[kb]
            d isa Distributions.Exponential ||
                throw(ArgumentError("discrete_model_moments requires memoryless Exponential exits; found branch dwell `$(typeof(d))` on species `:$sp_name`."))
            θ = Float64(Distributions.scale(d))
            (isfinite(θ) && θ > 0.0) ||
                throw(DomainError(θ, "discrete_model_moments: invalid Exponential scale $θ on species `:$sp_name`."))
            if p_b > 0.0
                if ref_scale === nothing
                    ref_scale = θ
                elseif !isapprox(θ, ref_scale; rtol = 1e-12, atol = 1e-15)
                    throw(ArgumentError("discrete_model_moments rejects `@branch` on species `:$sp_name` with unequal Exponential branch means ($ref_scale vs $θ): a hyperexponential mixture is non-memoryless."))
                end
            end
            rates_map[r_idx] = p_b / θ
        end
        for (ke, r_idx) in enumerate(spec.ext_rx_idxs)
            d = spec.ext_dists[ke]
            d isa Distributions.Exponential ||
                throw(ArgumentError("discrete_model_moments requires memoryless Exponential exits; found external clock `$(typeof(d))` on species `:$sp_name`."))
            θ = Float64(Distributions.scale(d))
            (isfinite(θ) && θ > 0.0) ||
                throw(DomainError(θ, "discrete_model_moments: invalid Exponential scale $θ on species `:$sp_name`."))
            rates_map[r_idx] = 1.0 / θ
        end
        return rates_map
    else
        throw(ArgumentError("discrete_model_moments does not support autonomous exit policy `:$(spec.policy)` on species `:$sp_name`."))
    end
end

function _s4_extract_discrete_step_ops(prob::SellkeProblem, dt::Float64, hazard_mode::Symbol)
    report = prob.report
    sc = report.structural
    ad = sc.adapted

    # G03: Reject unsupported compilation levels, flows, interventions, kernels, contacts & non-fresh ICs
    if report.level === :rtc || report.level === :unsupported
        throw(ArgumentError("discrete_model_moments requires a `:final_size` or `:trajectory` model (not `:$(report.level)`). Reasons: $(join(report.reasons, "; "))"))
    end
    _has_problem_flow(prob) &&
        throw(ArgumentError("discrete_model_moments does not support `@flow` / continuous PDMPs."))
    _has_problem_interventions(prob) &&
        throw(ArgumentError("discrete_model_moments does not support embedded `@interventions`; supply an autonomous model."))
    (!ad.is_autonomous || any(rx -> rx.time_dependent, ad.reactions)) &&
        throw(ArgumentError("discrete_model_moments requires an autonomous time-homogeneous model."))
    _has_infectivity_kernels(ad) &&
        throw(ArgumentError("discrete_model_moments does not support `@infectivity` age-of-infection kernels."))
    _has_susceptibility_kernels(ad) &&
        throw(ArgumentError("discrete_model_moments does not support `@susceptibility` waning immunity kernels."))
    !isempty(_compile_driven_thresholds(report)) &&
        throw(ArgumentError("discrete_model_moments does not support generalized `[threshold = Dist]` clocks."))
    prob.initial_condition === :fresh ||
        throw(ArgumentError("discrete_model_moments requires `initial_condition = :fresh`; got `$(prob.initial_condition)`."))
    if haskey(prob.kwargs, :contact)
        c_kw = prob.kwargs[:contact]
        c_kw isa WellMixed ||
            throw(ArgumentError("discrete_model_moments supports well-mixed models only; got `contact = $(typeof(c_kw))` in problem kwargs."))
    end

    sus_dists, inf_dists = _get_cached_het_dists(report)
    (any(!isnothing, sus_dists) || any(!isnothing, inf_dists)) &&
        throw(ArgumentError("discrete_model_moments does not support individual susceptibility/infectivity heterogeneity."))

    # G02: Validate & extract exact autonomous exit rates from CompiledAutonomousExit
    auto_exits_vec = _get_cached_auto_exits_vec(report)
    _validate_discrete_prob_auto_exits(ad, sc, auto_exits_vec, hazard_mode)
    auto_rates_by_rx = Dict{Int, Float64}()
    for spec in auto_exits_vec
        spec === nothing && continue
        sp_rates = _s4_extract_auto_rates(spec, ad.species_names[spec.species_idx], hazard_mode)
        merge!(auto_rates_by_rx, sp_rates)
    end

    n_sp = length(ad.species_names)
    # G13: Exclude declared counter species from epidemiological population N
    counter_set = isempty(sc.counter_indices) ? nothing : Set(sc.counter_indices)
    N = counter_set === nothing ? sum(prob.u0) :
        sum(prob.u0[j] for j in 1:n_sp if !(j in counter_set); init = 0)
    N > 0 || throw(ArgumentError("discrete_model_moments requires positive non-counter initial population N > 0."))

    active_rxs = sort(collect(report.active_reactions))
    isempty(active_rxs) && throw(ArgumentError("discrete_model_moments requires at least one active reaction."))

    n_rx = length(active_rxs)
    rx_src = Vector{Int}(undef, n_rx)
    rx_net = zeros(Float64, n_sp, n_rx)
    rxs_by_src = [Int[] for _ in 1:n_sp]

    # Classify each active reaction as autonomous (constant compiled rate) or driven (symbolic hazard)
    is_auto_rx = falses(n_rx)
    auto_const_rate = zeros(Float64, n_rx)
    driven_k_list = Int[]
    driven_r_list = Int[]
    driven_h_exprs = Any[]

    for (k, r_idx) in enumerate(active_rxs)
        kind = sc.reaction_kinds[r_idx]
        if kind === :general_rtc || kind === :entry
            throw(ArgumentError("discrete_model_moments does not support `:$kind` reaction `$(ad.reactions[r_idx].id)`."))
        end
        rx = ad.reactions[r_idx]
        consumed = Tuple{Int, Int}[]
        for (sp, Δ) in rx.net
            rx_net[sp, k] = Float64(Δ)
            if Δ < 0
                push!(consumed, (sp, -Δ))
            end
        end
        if length(consumed) != 1 || consumed[1][2] != 1
            throw(ArgumentError("discrete_model_moments requires every active reaction to consume exactly 1 individual of a single source species (unsupported reaction `$(rx.id)`)."))
        end
        src_sp = consumed[1][1]
        # G03 / G12: Reject homodimer / multi-body consumption on src_sp (e.g., 2I -> I + R)
        src_sub_stoich = sum(c for (sp, c) in rx.substrates if sp == src_sp; init = 0)
        if src_sub_stoich != 1
            throw(ArgumentError("discrete_model_moments requires first-order source stoichiometry on `$(ad.species_names[src_sp])`; reaction `$(rx.id)` has substrate stoichiometry $src_sub_stoich."))
        end
        rx_src[k] = src_sp
        push!(rxs_by_src[src_sp], k)

        if kind === :autonomous || haskey(auto_rates_by_rx, r_idx)
            haskey(auto_rates_by_rx, r_idx) ||
                throw(ArgumentError("discrete_model_moments: missing compiled autonomous exit rate for reaction `$(rx.id)`."))
            is_auto_rx[k] = true
            auto_const_rate[k] = auto_rates_by_rx[r_idx]
        else
            sc.per_capita_hazards[r_idx] !== nothing ||
                throw(ArgumentError("discrete_model_moments: missing per-capita hazard expression for driven reaction `$(rx.id)`."))
            push!(driven_k_list, k)
            push!(driven_r_list, r_idx)
            push!(driven_h_exprs, sc.per_capita_hazards[r_idx])
        end
    end

    # Compile driven hazard functions AND exact symbolic partial derivatives ∂h_r / ∂u_j (G12)
    t0 = Float64(prob.tspan[1])
    n_drv = length(driven_k_list)
    driven_h_eval = n_drv > 0 ?
        _compile_hazard_functions(ad, driven_h_exprs, report.param_values; cache_key = nothing) : nothing

    # Build exact symbolic Jacobian entries dh_exprs[(d_idx - 1)*n_sp + j] = ∂h_d / ∂u_j
    dh_eval = if n_drv > 0
        dh_exprs = Vector{Any}(undef, n_drv * n_sp)
        Base.@lock _SYMBOLICS_LOCK begin
            for d_idx in 1:n_drv
                hex = driven_h_exprs[d_idx]
                for j in 1:n_sp
                    dh_exprs[(d_idx - 1) * n_sp + j] = Symbolics.derivative(hex, ad.species[j])
                end
            end
        end
        _compile_hazard_functions(ad, dh_exprs, report.param_values; cache_key = nothing)
    else
        nothing
    end

    # G01: Reuse simulator's exact probability-mode Reed-Frost linear donor metadata
    prob_infos = (hazard_mode === :probability && n_drv > 0) ?
        (Base.@lock _SYMBOLICS_LOCK _build_discrete_prob_info(ad, sc, driven_r_list, report.param_values)) :
        _DiscreteProbRxInfo[]

    # Validate autonomous probabilities in :probability mode upfront
    if hazard_mode === :probability
        for k in 1:n_rx
            is_auto_rx[k] || continue
            pk = auto_const_rate[k]
            (isfinite(pk) && 0.0 <= pk <= 1.0) ||
                throw(DomainError(pk, "discrete_model_moments(hazard_mode=:probability): autonomous exit probability for reaction `$(ad.reactions[active_rxs[k]].id)` must lie in [0, 1]; got $pk."))
        end
    end

    # Evaluate exact step probabilities q[1..n_rx] AND exact analytical Jacobian dq_dx[1..n_rx, 1..n_sp]
    h_drv_buf = Vector{Float64}(undef, n_drv)
    dh_drv_buf = Vector{Float64}(undef, n_drv * n_sp)
    u_buf = Vector{Float64}(undef, n_sp)
    λ_step = Vector{Float64}(undef, n_rx)
    dλ_dx = zeros(Float64, n_rx, n_sp)

    function eval_q_and_dq!(q_out::Vector{Float64}, dq_dx::Matrix{Float64}, x::Vector{Float64})
        @inbounds for j in 1:n_sp
            u_buf[j] = Float64(N) * max(0.0, x[j])
        end
        if n_drv > 0
            driven_h_eval(h_drv_buf, u_buf, t0)
            dh_eval(dh_drv_buf, u_buf, t0)
        end

        fill!(λ_step, 0.0)
        fill!(dλ_dx, 0.0)

        # 1. Compute dimensionless step log-survival hazards λ_step[k] and exact partials ∂λ_step[k]/∂x_j
        @inbounds for k in 1:n_rx
            is_auto_rx[k] || continue
            if hazard_mode === :probability
                pk = auto_const_rate[k]
                λ_step[k] = reed_frost_rate(pk)
            else
                λ_step[k] = auto_const_rate[k] * dt
            end
        end
        @inbounds for d_idx in 1:n_drv
            k = driven_k_list[d_idx]
            if hazard_mode === :probability
                pinfo = prob_infos[d_idx]
                if pinfo.is_linear_pairwise
                    # Exact Reed-Frost: λ_step = ∑ (-log(1 - c_j)) * N * x_{d_j}
                    acc_λ = 0.0
                    for (m, d_sp) in enumerate(pinfo.donor_sps)
                        le_m = pinfo.log_escapes[m]
                        u_d = u_buf[d_sp]
                        if isinf(le_m)
                            u_d > 0.0 && (acc_λ = Inf)
                            dλ_dx[k, d_sp] = Inf
                        elseif le_m > 0.0
                            acc_λ += le_m * u_d
                            dλ_dx[k, d_sp] += le_m * Float64(N)
                        end
                    end
                    λ_step[k] = acc_λ
                else
                    pk = Float64(h_drv_buf[d_idx])
                    (isfinite(pk) && 0.0 <= pk <= 1.0) ||
                        throw(DomainError(pk, "discrete_model_moments(hazard_mode=:probability): per-step probability for reaction `$(ad.reactions[active_rxs[k]].id)` must lie in [0, 1]; got $pk."))
                    λ_step[k] = reed_frost_rate(pk)
                    if pk < 1.0
                        inv_om = Float64(N) / (1.0 - pk)
                        base_off = (d_idx - 1) * n_sp
                        for j in 1:n_sp
                            dλ_dx[k, j] = inv_om * Float64(dh_drv_buf[base_off + j])
                        end
                    end
                end
            else
                hk = Float64(h_drv_buf[d_idx])
                (isfinite(hk) && hk >= 0.0) ||
                    throw(DomainError(hk, "discrete_model_moments: per-capita hazard for reaction `$(ad.reactions[active_rxs[k]].id)` must be finite and >= 0; got $hk."))
                λ_step[k] = hk * dt
                scale_j = Float64(N) * dt
                base_off = (d_idx - 1) * n_sp
                for j in 1:n_sp
                    dλ_dx[k, j] = scale_j * Float64(dh_drv_buf[base_off + j])
                end
            end
        end

        # 2. Convert competing dimensionless step hazards λ_step[r] -> mutually exclusive q[r] & exact ∂q[r]/∂x_j
        fill!(dq_dx, 0.0)
        @inbounds for s in 1:n_sp
            idxs = rxs_by_src[s]
            isempty(idxs) && continue
            n_ones = 0
            λ_tot = 0.0
            for k in idxs
                lk = λ_step[k]
                if isinf(lk)
                    n_ones += 1
                else
                    λ_tot += lk
                end
            end
            if n_ones > 0
                w_one = 1.0 / Float64(n_ones)
                for k in idxs
                    q_out[k] = isinf(λ_step[k]) ? w_one : 0.0
                end
                # Saturated probability-1 exit has zero local derivative in the interior
                continue
            end
            if λ_tot == 0.0
                for k in idxs
                    q_out[k] = 0.0
                    for j in 1:n_sp
                        # Exact limit as λ_tot -> 0+: ∂q_k / ∂x_j = ∂λ_k / ∂x_j
                        dq_dx[k, j] = isfinite(dλ_dx[k, j]) ? dλ_dx[k, j] : 0.0
                    end
                end
            else
                p_tot = -expm1(-λ_tot)
                e_neg = exp(-λ_tot)
                inv_λ = 1.0 / λ_tot
                c1 = p_tot * inv_λ
                # Cancellation-free c2 = (λ_tot * exp(-λ_tot) - (1 - exp(-λ_tot))) / λ_tot^2
                c2 = λ_tot < 1e-4 ?
                    (-0.5 + λ_tot / 3.0 - (λ_tot * λ_tot) / 8.0) :
                    ((λ_tot * e_neg - p_tot) * inv_λ * inv_λ)
                for k in idxs
                    q_out[k] = c1 * λ_step[k]
                end
                for j in 1:n_sp
                    dλ_tot_j = 0.0
                    for k in idxs
                        dλ_tot_j += dλ_dx[k, j]
                    end
                    for k in idxs
                        dq_dx[k, j] = c1 * dλ_dx[k, j] + (λ_step[k] * c2) * dλ_tot_j
                    end
                end
            end
        end
        return nothing
    end

    return (n_sp = n_sp, N = N, species_names = copy(ad.species_names),
            active_rxs = active_rxs,
            reaction_ids = Symbol[ad.reactions[r].id for r in active_rxs],
            rx_src = rx_src, rxs_by_src = rxs_by_src, rx_net = rx_net,
            eval_q_and_dq! = eval_q_and_dq!)
end

# ---------------------------------------------------------------------------
# 1. Action-Indexed Exact Discrete Oracle & Epoch Kernel Composition
# ---------------------------------------------------------------------------

"""
    ActionIndexedDiscreteOracle{A}

Collection of `ExactDiscreteOracle`s indexed by admissible actions `a::A` on a
**strictly identical** `(S, I, R)` state ordering, state-index map, and initial state index.

Fields:
- `action_ids::Vector{A}`: ordered action identifiers
- `action_index::Dict{A, Int}`: lookup from action ID to index in `oracles`
- `oracles::Vector{ExactDiscreteOracle}`: per-action exact DTMC oracles (sharing canonical `states` and `state_index`)
- `states::Vector{Tuple{Int, Int, Int}}`: shared `(S, I, R)` state vector
- `state_index::Dict{Tuple{Int, Int, Int}, Int}`: shared state-index map
- `initial_index::Int`: index of `(S0, I0, N - S0 - I0)`
- `N::Int`, `S0::Int`, `I0::Int`, `dt::Float64`

Supports `ao[action_id]`, `keys(ao)`, `length(ao)`, `haskey(ao, action_id)`,
`compose_epoch_kernel`, and `discrete_transition_reward_moments`.
"""
struct ActionIndexedDiscreteOracle{A}
    action_ids::Vector{A}
    action_index::Dict{A, Int}
    oracles::Vector{ExactDiscreteOracle}
    states::Vector{Tuple{Int, Int, Int}}
    state_index::Dict{Tuple{Int, Int, Int}, Int}
    initial_index::Int
    N::Int
    S0::Int
    I0::Int
    dt::Float64
end

Base.length(ao::ActionIndexedDiscreteOracle) = length(ao.action_ids)
Base.keys(ao::ActionIndexedDiscreteOracle) = ao.action_ids
Base.haskey(ao::ActionIndexedDiscreteOracle, a) = haskey(ao.action_index, a)
function Base.getindex(ao::ActionIndexedDiscreteOracle, a)
    haskey(ao.action_index, a) ||
        throw(KeyError("Unknown action `$a`; available actions: $(ao.action_ids)."))
    return ao.oracles[ao.action_index[a]]
end

function Base.show(io::IO, ao::ActionIndexedDiscreteOracle)
    print(io, "ActionIndexedDiscreteOracle(actions=", ao.action_ids,
          ", n_states=", length(ao.states), ", dt=", ao.dt, ")")
end

"""
    build_action_indexed_sir_oracle(S0::Int, I0::Int, actions;
                                    N::Int = S0 + I0, dt::Real = 1.0,
                                    max_states::Int = 5000) -> ActionIndexedDiscreteOracle

Construct one `ExactDiscreteOracle` per admissible action in `actions` sharing one
canonical `(S, I, R)` state ordering and index map.

`actions` may be a vector of `action_id => (β = ..., γ = ...)` pairs,
`action_id => (β, γ)` pairs, or an `AbstractDict` mapping action IDs to
`(β = ..., γ = ...)` or `(β, γ)`.
"""
function build_action_indexed_sir_oracle(S0::Int, I0::Int, actions;
                                         N::Int = S0 + I0,
                                         dt::Real = 1.0,
                                         max_states::Int = 5000)
    pairs = collect(actions)
    isempty(pairs) && throw(ArgumentError("build_action_indexed_sir_oracle requires at least one action."))
    action_ids = [first(pr) for pr in pairs]
    allunique(action_ids) ||
        throw(ArgumentError("Duplicate action identifiers in `actions`: $action_ids."))
    A = eltype(action_ids)
    a_ids = A[a for a in action_ids]
    a_idx = Dict{A, Int}()
    oracles = Vector{ExactDiscreteOracle}(undef, length(pairs))

    ref_states = nothing
    ref_index = nothing
    for (k, pr) in enumerate(pairs)
        aid = a_ids[k]
        βk, γk = _s4_parse_action_spec(last(pr))
        ok = build_discrete_sir_oracle(S0, I0, βk, γk; N = N, dt = dt, max_states = max_states)
        if ref_states === nothing
            ref_states = ok.states
            ref_index = ok.state_index
            oracles[k] = ok
        else
            # Share the canonical state vector and state_index object across actions (G26)
            oracles[k] = ExactDiscreteOracle(ref_states, ref_index, ok.P, ok.dP, ok.initial_index, ok.dt)
        end
        a_idx[aid] = k
    end
    ref = _s4_check_common_oracles(oracles)
    return ActionIndexedDiscreteOracle{A}(a_ids, a_idx, oracles, ref.states, ref.state_index,
                                          ref.initial_index, N, S0, I0, Float64(dt))
end

"""
    compose_epoch_kernel(oracles::AbstractVector{ExactDiscreteOracle};
                         dβ_weights = nothing, dγ_weights = nothing) -> ExactDiscreteOracle
    compose_epoch_kernel(ao::ActionIndexedDiscreteOracle, action_schedule::AbstractVector;
                         dβ_weights = nothing, dγ_weights = nothing) -> ExactDiscreteOracle

Compose a chronological sequence of single-step `ExactDiscreteOracle`s into a single
multi-step epoch kernel

```text
P_epoch   = P_1 * P_2 * ... * P_m
∂P_epoch  = ∑_{r=1}^m w_r * (P_1 ... P_{r-1}) * ∂P_r * (P_{r+1} ... P_m)
```

preserving row-stochasticity and exact zero-row-sum parameter sensitivities.
Optional `dβ_weights` / `dγ_weights` supply chain-rule multipliers `∂β_r/∂β_0` or
`∂γ_r/∂γ_0` when actions scale a shared baseline parameter (default: all ones).
"""
function compose_epoch_kernel(oracles::AbstractVector{ExactDiscreteOracle};
                              dβ_weights = nothing,
                              dγ_weights = nothing)::ExactDiscreteOracle
    isempty(oracles) &&
        throw(ArgumentError("compose_epoch_kernel(oracles) requires at least one oracle (use `compose_epoch_kernel(ao, [])` for a 0-step identity kernel)."))
    ref = _s4_check_common_oracles(oracles)
    m = length(oracles)
    wβ = _s4_validate_param_weights(dβ_weights, m)
    wγ = _s4_validate_param_weights(dγ_weights, m)

    P_acc = copy(oracles[1].P)
    dP_β = wβ[1] .* oracles[1].dP[:β]
    dP_γ = wγ[1] .* oracles[1].dP[:γ]
    tot_dt = oracles[1].dt

    for r in 2:m
        Pr = oracles[r].P
        dP_β = dP_β * Pr .+ P_acc * (wβ[r] .* oracles[r].dP[:β])
        dP_γ = dP_γ * Pr .+ P_acc * (wγ[r] .* oracles[r].dP[:γ])
        P_acc = P_acc * Pr
        tot_dt += oracles[r].dt
    end

    return ExactDiscreteOracle(ref.states, ref.state_index, P_acc,
                               Dict(:β => dP_β, :γ => dP_γ),
                               ref.initial_index, tot_dt)
end

function compose_epoch_kernel(ao::ActionIndexedDiscreteOracle,
                              action_schedule::AbstractVector;
                              dβ_weights = nothing,
                              dγ_weights = nothing)::ExactDiscreteOracle
    m = length(action_schedule)
    if m == 0
        _s4_validate_param_weights(dβ_weights, 0)
        _s4_validate_param_weights(dγ_weights, 0)
        n = length(ao.states)
        I_mat = Matrix{Float64}(LinearAlgebra.I, n, n)
        Z_mat = zeros(Float64, n, n)
        return ExactDiscreteOracle(ao.states, ao.state_index, I_mat,
                                   Dict(:β => Z_mat, :γ => copy(Z_mat)),
                                   ao.initial_index, 0.0)
    end
    sched_oracles = ExactDiscreteOracle[ao[a] for a in action_schedule]
    return compose_epoch_kernel(sched_oracles; dβ_weights = dβ_weights, dγ_weights = dγ_weights)
end

# ---------------------------------------------------------------------------
# 2. Incidence-Augmented Joint State-Incidence Oracle
# ---------------------------------------------------------------------------

"""
    AugmentedDiscreteOracle

Exact finite-state DTMC oracle on augmented states `(S, I, R, C)` tracking both
compartmental occupancy `(S, I, R)` and incidence `C`:
- `mode === :step`: `C` is the new-infection count on the most recent step
  (restricted to reachable states `0 <= C <= min(S0 - S, I)` since newly infected
  individuals do not recover during their infection step).
- `mode === :epoch`: `C` is the cumulative new-infection count within the current
  multi-step epoch (`0 <= C <= S0 - S`, resettable via `reset_epoch_incidence`).

Fields:
- `states::Vector{Tuple{Int, Int, Int, Int}}`
- `state_index::Dict{Tuple{Int, Int, Int, Int}, Int}`
- `base_states::Vector{Tuple{Int, Int, Int}}`
- `base_state_index::Dict{Tuple{Int, Int, Int}, Int}`
- `P::Matrix{Float64}`
- `dP::Dict{Symbol, Matrix{Float64}}`
- `initial_index::Int`
- `dt::Float64`, `N::Int`, `S0::Int`, `I0::Int`, `mode::Symbol`
"""
struct AugmentedDiscreteOracle
    states::Vector{Tuple{Int, Int, Int, Int}}
    state_index::Dict{Tuple{Int, Int, Int, Int}, Int}
    base_states::Vector{Tuple{Int, Int, Int}}
    base_state_index::Dict{Tuple{Int, Int, Int}, Int}
    P::Matrix{Float64}
    dP::Dict{Symbol, Matrix{Float64}}
    initial_index::Int
    dt::Float64
    N::Int
    S0::Int
    I0::Int
    mode::Symbol
end

function Base.show(io::IO, o::AugmentedDiscreteOracle)
    print(io, "AugmentedDiscreteOracle(mode=:", o.mode,
          ", n_states=", length(o.states), ", dt=", o.dt, ")")
end

"""
    build_incidence_augmented_sir_oracle(S0::Int, I0::Int, β::Real, γ::Real;
                                         N::Int = S0 + I0, dt::Real = 1.0,
                                         mode::Symbol = :step,
                                         max_states::Int = 5_000) -> AugmentedDiscreteOracle

Build an exact joint state-incidence synchronous binomial SIR transition matrix `P`
and exact analytical derivatives `∂P/∂β`, `∂P/∂γ` on `(S, I, R, C)`.
- `mode = :step`: `C` records new infections on the last step (`0 <= C <= min(S0 - S, I)`).
- `mode = :epoch`: `C` accumulates new infections across steps within an epoch (`0 <= C <= S0 - S`).

The state-space limit `max_states` is checked in closed form before allocating any
state tables or dense matrices.
"""
function build_incidence_augmented_sir_oracle(S0::Int, I0::Int, β::Real, γ::Real;
                                              N::Int = S0 + I0,
                                              dt::Real = 1.0,
                                              mode::Symbol = :step,
                                              max_states::Int = 5_000)::AugmentedDiscreteOracle
    (mode === :step || mode === :epoch) ||
        throw(ArgumentError("AugmentedDiscreteOracle `mode` must be `:step` or `:epoch`; got `:$mode`."))
    βf, γf, dtf = Float64(β), Float64(γ), Float64(dt)
    (S0 >= 0 && I0 >= 0 && N >= S0 + I0 && isfinite(βf) && βf >= 0.0 &&
     isfinite(γf) && γf >= 0.0 && isfinite(dtf) && dtf > 0.0 && max_states >= 1) ||
        throw(ArgumentError("Invalid parameters for build_incidence_augmented_sir_oracle."))

    # G11: Pre-allocation state-space bound check (never allocates base_states before rejecting!)
    est_aug = _s4_count_augmented_states(S0, I0, mode, max_states)
    est_aug <= Int128(max_states) ||
        throw(ArgumentError("build_incidence_augmented_sir_oracle: augmented state space size (>=$est_aug) exceeds max_states = $max_states; pass a larger `max_states` if intended."))

    R0_init = N - S0 - I0
    base_states = Tuple{Int, Int, Int}[]
    base_state_index = Dict{Tuple{Int, Int, Int}, Int}()
    for s in 0:S0
        for i in 0:(S0 + I0 - s)
            r = N - s - i
            r >= R0_init || continue
            st = (s, i, r)
            push!(base_states, st)
            base_state_index[st] = length(base_states)
        end
    end

    states = Tuple{Int, Int, Int, Int}[]
    state_index = Dict{Tuple{Int, Int, Int, Int}, Int}()
    sizehint!(states, Int(est_aug))
    for (s, i, r) in base_states
        # G26: In :step mode, newly infected individuals cannot recover in the same step => c <= min(S0 - s, i)
        c_hi = mode === :step ? min(S0 - s, i) : (S0 - s)
        for c_acc in 0:c_hi
            st = (s, i, r, c_acc)
            push!(states, st)
            state_index[st] = length(states)
        end
    end

    n_st = length(states)
    P = zeros(Float64, n_st, n_st)
    dP_β = zeros(Float64, n_st, n_st)
    dP_γ = zeros(Float64, n_st, n_st)

    hR = γf * dtf
    dpR_dγ = _dm_safe_exp_prod(dtf, 1.0, hR)

    for (idx, (s, i, r, c_acc)) in enumerate(states)
        hI = (N > 0 && i > 0) ? _dm_safe_prod3(βf, dtf, Float64(i) / Float64(N)) : 0.0
        dpI_dβ = (N > 0 && i > 0) ? _dm_safe_exp_prod(Float64(i) / Float64(N), dtf, hI) : 0.0
        for c in 0:s
            pc, dpc_dpI = _binom_pmf_and_dp_hazard(s, c, hI)
            c_next = mode === :step ? c : (c_acc + c)
            for d in 0:i
                pd, dpd_dpR = _binom_pmf_and_dp_hazard(i, d, hR)
                jdx = state_index[(s - c, i + c - d, r + d, c_next)]
                P[idx, jdx] += pc * pd
                dP_β[idx, jdx] += _dm_safe_prod3(dpc_dpI, dpI_dβ, pd)
                dP_γ[idx, jdx] += _dm_safe_prod3(pc, dpd_dpR, dpR_dγ)
            end
        end
    end

    init_idx = state_index[(S0, I0, R0_init, 0)]
    return AugmentedDiscreteOracle(states, state_index, base_states, base_state_index,
                                   P, Dict(:β => dP_β, :γ => dP_γ),
                                   init_idx, dtf, N, S0, I0, mode)
end

"""
    reset_epoch_incidence(aug::AugmentedDiscreteOracle, μ::AbstractVector{<:Real}) -> Vector{Float64}
    reset_epoch_incidence(aug::AugmentedDiscreteOracle, res::NamedTuple) -> NamedTuple

Collapse the incidence coordinate `C` of an augmented vector `μ` (either a probability
distribution `pmf` or a linear sensitivity vector `dpmf`) onto `C = 0` while preserving
the exact `(S, I, R)` marginal.

When passed a propagation result `res` from `discrete_augmented_propagate`, resets **both**
`res.pmf` and `res.dpmf` linearly (`(pmf = ..., dpmf = ...)`) so multi-epoch sensitivity
propagation preserves exact parameter derivatives across epoch boundaries.
"""
function reset_epoch_incidence(aug::AugmentedDiscreteOracle, μ::AbstractVector{<:Real})::Vector{Float64}
    n = length(aug.states)
    length(μ) == n || throw(ArgumentError("μ length $(length(μ)) != n_states ($n)."))
    out = zeros(Float64, n)
    @inbounds for (idx, (s, i, r, _)) in enumerate(aug.states)
        val = Float64(μ[idx])
        isfinite(val) || throw(ArgumentError("reset_epoch_incidence requires finite entries; got $val at index $idx."))
        val == 0.0 && continue
        out[aug.state_index[(s, i, r, 0)]] += val
    end
    return out
end

function reset_epoch_incidence(aug::AugmentedDiscreteOracle, res::NamedTuple)
    hasproperty(res, :pmf) ||
        throw(ArgumentError("reset_epoch_incidence(aug, res::NamedTuple) requires a `:pmf` field."))
    pmf_r = reset_epoch_incidence(aug, res.pmf)
    dpmf_r = (hasproperty(res, :dpmf) && res.dpmf !== nothing) ?
        reset_epoch_incidence(aug, res.dpmf) : nothing
    return (pmf = pmf_r, dpmf = dpmf_r)
end

"""
    discrete_augmented_propagate(aug::AugmentedDiscreteOracle, K::Int;
                                 param = nothing, f = nothing,
                                 init_dist = nothing, init_ddist = nothing) -> NamedTuple

Propagate the exact joint distribution `μ_K` over `(S, I, R, C)` (and optional exact
sensitivity `∂μ_K / ∂param`) for `K` steps. Returns `(pmf, dpmf, state_pmf,
incidence_pmf, expectation, gradient)`, where `state_pmf` is marginalized onto
`aug.base_states` and `incidence_pmf[c + 1] = P(C_K = c)` for `c = 0:S0`.

When chaining multiple epochs with `param !== nothing`, pass **both**
`init_dist = reset.pmf` and `init_ddist = reset.dpmf` (via `reset = reset_epoch_incidence(aug, prev)`).
"""
function discrete_augmented_propagate(aug::AugmentedDiscreteOracle, K::Int;
                                      param::Union{Nothing, Symbol} = nothing,
                                      f = nothing,
                                      init_dist::Union{Nothing, AbstractVector{<:Real}} = nothing,
                                      init_ddist::Union{Nothing, AbstractVector{<:Real}} = nothing)
    K >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    n = length(aug.states)
    μ = if init_dist === nothing
        v = zeros(Float64, n)
        v[aug.initial_index] = 1.0
        v
    else
        _s4_validate_init_dist(init_dist, n)
    end
    if init_ddist !== nothing && param === nothing
        throw(ArgumentError("init_ddist was provided without specifying `param`."))
    end
    dP = if param !== nothing
        haskey(aug.dP, param) ||
            throw(ArgumentError("Unknown param :$param; available $(collect(keys(aug.dP)))."))
        aug.dP[param]
    else
        nothing
    end
    dμ = if param === nothing
        nothing
    elseif init_ddist === nothing
        zeros(Float64, n)
    else
        _s4_validate_init_ddist(init_ddist, n)
    end

    P = aug.P
    for _ in 1:K
        if dμ !== nothing
            dμ = vec(dμ' * P) .+ vec(μ' * dP)
        end
        μ = vec(μ' * P)
    end

    state_pmf = zeros(Float64, length(aug.base_states))
    inc_pmf = zeros(Float64, aug.S0 + 1)
    @inbounds for (idx, (s, i, r, c)) in enumerate(aug.states)
        p = μ[idx]
        state_pmf[aug.base_state_index[(s, i, r)]] += p
        inc_pmf[c + 1] += p
    end

    if f === nothing
        return (pmf = μ, dpmf = dμ, state_pmf = state_pmf, incidence_pmf = inc_pmf,
                expectation = nothing, gradient = nothing)
    end
    fv = _s4_eval_augmented_func(f, aug.states)
    exp_val = LinearAlgebra.dot(μ, fv)
    grad_val = dμ === nothing ? nothing : LinearAlgebra.dot(dμ, fv)
    return (pmf = μ, dpmf = dμ, state_pmf = state_pmf, incidence_pmf = inc_pmf,
            expectation = exp_val, gradient = grad_val)
end

# ---------------------------------------------------------------------------
# 3. Exact Transition-Reward Moments, Cross-Covariances & Path Enumeration
# ---------------------------------------------------------------------------

"""
    TransitionRewardMoments

Exact first and second moments, variance, and optional analytical parameter
sensitivities for a cumulative transition reward
`W = ∑_{k=1}^K R_k(X_{k-1}, X_k) + R_term(X_K)` on a discrete-time SIR schedule.

Fields:
- `mean::Float64`: `E[W]`
- `second_moment::Float64`: `E[W^2]`
- `variance::Float64`: `Var(W)` (computed via cancellation-free Sobel Law-of-Total-Variance DP)
- `std::Float64`: `sqrt(variance)`
- `param::Union{Nothing, Symbol}`: differentiated parameter (`:β`, `:γ`, or `nothing`)
- `dmean::Union{Nothing, Float64}`: exact `∂E[W] / ∂param`
- `dvariance::Union{Nothing, Float64}`: exact `∂Var(W) / ∂param`
- `state_means::Vector{Float64}`: `E[W | X_0 = s]` for all states `s`
- `state_variances::Vector{Float64}`: `Var(W | X_0 = s)` for all states `s`
"""
struct TransitionRewardMoments
    mean::Float64
    second_moment::Float64
    variance::Float64
    std::Float64
    param::Union{Nothing, Symbol}
    dmean::Union{Nothing, Float64}
    dvariance::Union{Nothing, Float64}
    state_means::Vector{Float64}
    state_variances::Vector{Float64}
end

function Base.show(io::IO, m::TransitionRewardMoments)
    print(io, "TransitionRewardMoments(mean=", round(m.mean; sigdigits = 6),
          ", var=", round(m.variance; sigdigits = 6))
    if m.param !== nothing
        print(io, ", dmean/d", m.param, "=", round(m.dmean; sigdigits = 5),
              ", dvar/d", m.param, "=", round(m.dvariance; sigdigits = 5))
    end
    print(io, ")")
end

"""
    discrete_transition_reward_moments(oracles::AbstractVector{ExactDiscreteOracle};
                                       step_reward = nothing,
                                       terminal_reward = nothing,
                                       param = nothing,
                                       param_weights = nothing) -> TransitionRewardMoments
    discrete_transition_reward_moments(ao::ActionIndexedDiscreteOracle, action_schedule; kwargs...)
    discrete_transition_reward_moments(oracle::ExactDiscreteOracle, K::Int; kwargs...)

Compute exact `E[W]`, `E[W^2]`, `Var(W)`, and (when `param ∈ (:β, :γ)`) exact
analytical derivatives `∂E[W]/∂param` and `∂Var(W)/∂param` for the cumulative
transition reward `W = ∑_{k=1}^K R_k(X_{k-1}, X_k) + R_term(X_K)` using the
cancellation-free Law-of-Total-Variance backward dynamic program (Sobel 1982).

`step_reward` may be:
- `nothing` (zero step rewards),
- a callable `(k, st_prev, st_next, c, d) -> Real` (where `c = S_prev - S_next` and
  `d = R_next - R_prev`), `(k, st_prev, st_next) -> Real`, or `(st_prev, st_next) -> Real`,
- a single `n_states × n_states` reward matrix (stationary), or
- a vector of `K` matrices of size `n_states × n_states`.

`terminal_reward` may be `nothing`, a callable `(S, I, R) -> Real` / `st -> Real`, or
a vector of length `n_states`.
"""
function discrete_transition_reward_moments(oracles::AbstractVector{ExactDiscreteOracle};
                                            step_reward = nothing,
                                            terminal_reward = nothing,
                                            param::Union{Nothing, Symbol} = nothing,
                                            param_weights = nothing)::TransitionRewardMoments
    K = length(oracles)
    K >= 1 || throw(ArgumentError("discrete_transition_reward_moments(oracles) requires K >= 1; pass `(oracle, 0)` or `(ao, [])` for K = 0."))
    ref = _s4_check_common_oracles(oracles)
    n = length(ref.states)
    w_p = param === nothing ? nothing : _s4_validate_param_weights(param_weights, K)

    if param !== nothing
        for k in 1:K
            haskey(oracles[k].dP, param) ||
                throw(ArgumentError("Unknown param :$param at step $k; available $(collect(keys(oracles[k].dP)))."))
        end
    end

    m = _s4_eval_terminal_reward(terminal_reward, ref.states)
    v = zeros(Float64, n)
    dm = param === nothing ? nothing : zeros(Float64, n)
    dv = param === nothing ? nothing : zeros(Float64, n)

    m_prev = Vector{Float64}(undef, n)
    v_prev = Vector{Float64}(undef, n)
    dm_prev = param === nothing ? nothing : Vector{Float64}(undef, n)
    dv_prev = param === nothing ? nothing : Vector{Float64}(undef, n)

    for k in K:-1:1
        ok = oracles[k]
        Pk = ok.P
        dPk = param === nothing ? nothing : ok.dP[param]
        wk = w_p === nothing ? 0.0 : w_p[k]
        # G23: Only treat derivative-only transitions as active when wk != 0
        dP_eff = (dPk !== nothing && wk != 0.0) ? dPk : nothing
        Rk = _s4_step_reward_matrix(step_reward, k, ok, dP_eff)

        @inbounds for i in 1:n
            # G20: Reference-shifted mean & exact constant-outcome detection prevent 1e-31 phantom variance
            has_ref = false
            t_ref = 0.0
            all_const = true
            for j in 1:n
                pij = Pk[i, j]
                pij == 0.0 && continue
                tot_ij = Rk[i, j] + m[j]
                if !has_ref
                    t_ref = tot_ij
                    has_ref = true
                elseif tot_ij != t_ref
                    all_const = false
                end
            end
            mi = t_ref
            if has_ref && !all_const
                acc_shift = 0.0
                for j in 1:n
                    pij = Pk[i, j]
                    pij == 0.0 && continue
                    acc_shift += pij * ((Rk[i, j] + m[j]) - t_ref)
                end
                mi = t_ref + acc_shift
            end
            m_prev[i] = mi

            vi = 0.0
            for j in 1:n
                pij = Pk[i, j]
                pij == 0.0 && continue
                δ = all_const ? 0.0 : ((Rk[i, j] + m[j]) - mi)
                vi += pij * (v[j] + δ * δ)
            end
            v_prev[i] = vi

            if dPk !== nothing
                dmi = 0.0
                dvi = 0.0
                for j in 1:n
                    pij = Pk[i, j]
                    dpij = wk == 0.0 ? 0.0 : (wk * dPk[i, j])
                    (pij == 0.0 && dpij == 0.0) && continue
                    tot_ij = Rk[i, j] + m[j]
                    δ = (all_const && pij != 0.0) ? 0.0 : (tot_ij - mi)
                    if dpij != 0.0
                        dmi += dpij * tot_ij
                        dvi += dpij * (v[j] + δ * δ)
                    end
                    if pij != 0.0
                        dmi += pij * dm[j]
                        dvi += pij * (dv[j] + 2.0 * δ * dm[j])
                    end
                end
                dm_prev[i] = dmi
                dv_prev[i] = dvi
            end
        end

        copyto!(m, m_prev)
        copyto!(v, v_prev)
        if dm !== nothing
            copyto!(dm, dm_prev)
            copyto!(dv, dv_prev)
        end
    end

    i0 = ref.initial_index
    μ0 = m[i0]
    v0 = max(0.0, v[i0])
    m2_0 = v0 + μ0 * μ0
    dμ0 = dm === nothing ? nothing : dm[i0]
    dv0 = dv === nothing ? nothing : dv[i0]
    return TransitionRewardMoments(μ0, m2_0, v0, sqrt(v0), param, dμ0, dv0, m, v)
end

function discrete_transition_reward_moments(oracle::ExactDiscreteOracle, K::Int;
                                            step_reward = nothing,
                                            terminal_reward = nothing,
                                            param::Union{Nothing, Symbol} = nothing,
                                            param_weights = nothing)::TransitionRewardMoments
    K >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    if K == 0
        # G23: Validate param and param_weights even when K == 0
        _s4_check_common_oracles(ExactDiscreteOracle[oracle])
        if param !== nothing
            haskey(oracle.dP, param) ||
                throw(ArgumentError("Unknown param :$param; available $(collect(keys(oracle.dP)))."))
            _s4_validate_param_weights(param_weights, 0)
        elseif param_weights !== nothing
            _s4_validate_param_weights(param_weights, 0)
        end
        m = _s4_eval_terminal_reward(terminal_reward, oracle.states)
        v = zeros(Float64, length(oracle.states))
        i0 = oracle.initial_index
        μ0 = m[i0]
        return TransitionRewardMoments(μ0, μ0 * μ0, 0.0, 0.0, param,
                                       param === nothing ? nothing : 0.0,
                                       param === nothing ? nothing : 0.0, m, v)
    end
    return discrete_transition_reward_moments(fill(oracle, K);
                                              step_reward = step_reward,
                                              terminal_reward = terminal_reward,
                                              param = param,
                                              param_weights = param_weights)
end

function discrete_transition_reward_moments(ao::ActionIndexedDiscreteOracle,
                                            action_schedule::AbstractVector;
                                            step_reward = nothing,
                                            terminal_reward = nothing,
                                            param::Union{Nothing, Symbol} = nothing,
                                            param_weights = nothing)::TransitionRewardMoments
    if isempty(action_schedule)
        return discrete_transition_reward_moments(ao.oracles[1], 0;
                                                  step_reward = step_reward,
                                                  terminal_reward = terminal_reward,
                                                  param = param,
                                                  param_weights = param_weights)
    end
    sched = ExactDiscreteOracle[ao[a] for a in action_schedule]
    return discrete_transition_reward_moments(sched;
                                              step_reward = step_reward,
                                              terminal_reward = terminal_reward,
                                              param = param,
                                              param_weights = param_weights)
end

"""
    discrete_transition_reward_covariance(oracles::AbstractVector{ExactDiscreteOracle};
                                          step_reward1 = nothing, terminal_reward1 = nothing,
                                          step_reward2 = nothing, terminal_reward2 = nothing) -> NamedTuple
    discrete_transition_reward_covariance(ao::ActionIndexedDiscreteOracle, action_schedule; kwargs...)
    discrete_transition_reward_covariance(oracle::ExactDiscreteOracle, K::Int; kwargs...)

Compute exact `(mean1, mean2, var1, var2, covariance, correlation)` between two
cumulative transition functionals `W_1` and `W_2` on the same discrete-time SIR
schedule using the exact Law-of-Total-Covariance backward DP (e.g., cross-time
incidence covariance `Cov(C_s, C_t)` or reward–burden covariance).
Returns `correlation = NaN` whenever either functional is degenerate (`var == 0`).
"""
function discrete_transition_reward_covariance(oracles::AbstractVector{ExactDiscreteOracle};
                                               step_reward1 = nothing,
                                               terminal_reward1 = nothing,
                                               step_reward2 = nothing,
                                               terminal_reward2 = nothing)
    K = length(oracles)
    K >= 1 || throw(ArgumentError("discrete_transition_reward_covariance(oracles) requires K >= 1."))
    ref = _s4_check_common_oracles(oracles)
    n = length(ref.states)

    m1 = _s4_eval_terminal_reward(terminal_reward1, ref.states)
    m2 = _s4_eval_terminal_reward(terminal_reward2, ref.states)
    v1 = zeros(Float64, n)
    v2 = zeros(Float64, n)
    cv = zeros(Float64, n)

    m1_p = Vector{Float64}(undef, n)
    m2_p = Vector{Float64}(undef, n)
    v1_p = Vector{Float64}(undef, n)
    v2_p = Vector{Float64}(undef, n)
    cv_p = Vector{Float64}(undef, n)

    for k in K:-1:1
        ok = oracles[k]
        Pk = ok.P
        R1 = _s4_step_reward_matrix(step_reward1, k, ok, nothing)
        R2 = _s4_step_reward_matrix(step_reward2, k, ok, nothing)

        @inbounds for i in 1:n
            # G20: Reference-shifted means & exact constant-outcome detection
            has_ref = false
            t1_ref = 0.0; t2_ref = 0.0
            c1_const = true; c2_const = true
            for j in 1:n
                pij = Pk[i, j]
                pij == 0.0 && continue
                t1 = R1[i, j] + m1[j]
                t2 = R2[i, j] + m2[j]
                if !has_ref
                    t1_ref = t1; t2_ref = t2
                    has_ref = true
                else
                    t1 != t1_ref && (c1_const = false)
                    t2 != t2_ref && (c2_const = false)
                end
            end
            μ1i = t1_ref
            μ2i = t2_ref
            if has_ref && (!c1_const || !c2_const)
                s1_sh = 0.0; s2_sh = 0.0
                for j in 1:n
                    pij = Pk[i, j]
                    pij == 0.0 && continue
                    c1_const || (s1_sh += pij * ((R1[i, j] + m1[j]) - t1_ref))
                    c2_const || (s2_sh += pij * ((R2[i, j] + m2[j]) - t2_ref))
                end
                c1_const || (μ1i = t1_ref + s1_sh)
                c2_const || (μ2i = t2_ref + s2_sh)
            end
            m1_p[i] = μ1i
            m2_p[i] = μ2i

            s1 = 0.0
            s2 = 0.0
            sc = 0.0
            for j in 1:n
                pij = Pk[i, j]
                pij == 0.0 && continue
                d1 = c1_const ? 0.0 : ((R1[i, j] + m1[j]) - μ1i)
                d2 = c2_const ? 0.0 : ((R2[i, j] + m2[j]) - μ2i)
                s1 += pij * (v1[j] + d1 * d1)
                s2 += pij * (v2[j] + d2 * d2)
                sc += pij * (cv[j] + d1 * d2)
            end
            v1_p[i] = s1
            v2_p[i] = s2
            cv_p[i] = sc
        end

        copyto!(m1, m1_p); copyto!(m2, m2_p)
        copyto!(v1, v1_p); copyto!(v2, v2_p)
        copyto!(cv, cv_p)
    end

    i0 = ref.initial_index
    va1 = max(0.0, v1[i0])
    va2 = max(0.0, v2[i0])
    c0 = cv[i0]
    corr = (va1 > 0.0 && va2 > 0.0) ? clamp(c0 / sqrt(va1 * va2), -1.0, 1.0) : NaN
    return (mean1 = m1[i0], mean2 = m2[i0], var1 = va1, var2 = va2,
            covariance = c0, correlation = corr)
end

function discrete_transition_reward_covariance(oracle::ExactDiscreteOracle, K::Int; kwargs...)
    K >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    if K == 0
        _s4_check_common_oracles(ExactDiscreteOracle[oracle])
        m1 = _s4_eval_terminal_reward(get(kwargs, :terminal_reward1, nothing), oracle.states)
        m2 = _s4_eval_terminal_reward(get(kwargs, :terminal_reward2, nothing), oracle.states)
        i0 = oracle.initial_index
        return (mean1 = m1[i0], mean2 = m2[i0], var1 = 0.0, var2 = 0.0,
                covariance = 0.0, correlation = NaN)
    end
    return discrete_transition_reward_covariance(fill(oracle, K); kwargs...)
end

function discrete_transition_reward_covariance(ao::ActionIndexedDiscreteOracle,
                                               action_schedule::AbstractVector; kwargs...)
    if isempty(action_schedule)
        return discrete_transition_reward_covariance(ao.oracles[1], 0; kwargs...)
    end
    return discrete_transition_reward_covariance(ExactDiscreteOracle[ao[a] for a in action_schedule]; kwargs...)
end

"""
    discrete_path_reward_moments(oracles::AbstractVector{ExactDiscreteOracle};
                                 step_reward = nothing,
                                 terminal_reward = nothing,
                                 max_paths::Int = 500_000) -> NamedTuple
    discrete_path_reward_moments(ao::ActionIndexedDiscreteOracle, action_schedule; kwargs...)
    discrete_path_reward_moments(oracle::ExactDiscreteOracle, K::Int; kwargs...)

Independent brute-force exact path-enumeration oracle over all positive-probability
trajectories `(x_0, x_1, ..., x_K)`, returning `(mean, second_moment, variance,
std, n_paths, total_prob)`. Intended for validating dynamic programs on small
populations and short horizons.
"""
function discrete_path_reward_moments(oracles::AbstractVector{ExactDiscreteOracle};
                                      step_reward = nothing,
                                      terminal_reward = nothing,
                                      max_paths::Int = 500_000)
    K = length(oracles)
    K >= 1 || throw(ArgumentError("discrete_path_reward_moments(oracles) requires K >= 1."))
    max_paths >= 1 || throw(ArgumentError("max_paths must be >= 1."))
    ref = _s4_check_common_oracles(oracles)
    n = length(ref.states)
    term_v = _s4_eval_terminal_reward(terminal_reward, ref.states)

    # Precompute outgoing nonzero transitions & step rewards
    adj = [Vector{Vector{Tuple{Int, Float64, Float64}}}(undef, n) for _ in 1:K]
    for k in 1:K
        ok = oracles[k]
        Pk = ok.P
        Rk = _s4_step_reward_matrix(step_reward, k, ok, nothing)
        for i in 1:n
            edges = Tuple{Int, Float64, Float64}[]
            @inbounds for j in 1:n
                pij = Pk[i, j]
                pij > 0.0 && push!(edges, (j, pij, Rk[i, j]))
            end
            adj[k][i] = edges
        end
    end

    # Collect (prob, reward) for every reachable path via DFS
    path_probs = Float64[]
    path_rews = Float64[]
    n_paths_ref = Ref(0)

    function dfs(step::Int, state_i::Int, prob_acc::Float64, rew_acc::Float64)
        if step > K
            n_paths_ref[] += 1
            n_paths_ref[] <= max_paths ||
                throw(ArgumentError("discrete_path_reward_moments: path count exceeded max_paths = $max_paths; use discrete_transition_reward_moments (DP) instead."))
            push!(path_probs, prob_acc)
            push!(path_rews, rew_acc + term_v[state_i])
            return
        end
        for (j, pij, rij) in adj[step][state_i]
            dfs(step + 1, j, prob_acc * pij, rew_acc + rij)
        end
    end

    dfs(1, ref.initial_index, 1.0, 0.0)
    tot_p = sum(path_probs)
    r_ref = path_rews[1]
    all_const = all(==(r_ref), path_rews)
    μ = all_const ? r_ref : (r_ref + sum(path_probs[m] * (path_rews[m] - r_ref) for m in eachindex(path_probs)))
    var = all_const ? 0.0 : sum(path_probs[m] * (path_rews[m] - μ)^2 for m in eachindex(path_probs))
    m2 = var + μ * μ
    return (mean = μ, second_moment = m2, variance = max(0.0, var),
            std = sqrt(max(0.0, var)), n_paths = n_paths_ref[], total_prob = tot_p)
end

function discrete_path_reward_moments(oracle::ExactDiscreteOracle, K::Int; kwargs...)
    K >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    if K == 0
        _s4_check_common_oracles(ExactDiscreteOracle[oracle])
        term_v = _s4_eval_terminal_reward(get(kwargs, :terminal_reward, nothing), oracle.states)
        μ = term_v[oracle.initial_index]
        return (mean = μ, second_moment = μ * μ, variance = 0.0, std = 0.0,
                n_paths = 1, total_prob = 1.0)
    end
    return discrete_path_reward_moments(fill(oracle, K); kwargs...)
end

function discrete_path_reward_moments(ao::ActionIndexedDiscreteOracle,
                                      action_schedule::AbstractVector; kwargs...)
    if isempty(action_schedule)
        return discrete_path_reward_moments(ao.oracles[1], 0; kwargs...)
    end
    return discrete_path_reward_moments(ExactDiscreteOracle[ao[a] for a in action_schedule]; kwargs...)
end

# ---------------------------------------------------------------------------
# 4. Catalyst / Sellke Discrete Model Moment & Innovation Extractor
# ---------------------------------------------------------------------------

"""
    DiscreteModelMoments

Extracted deterministic discrete mean-field trajectory `x_{k+1} = F(x_k)`, per-step
conditional reaction increments `μ_r(x_k)`, Multinomial competing-exit innovation
covariances evaluated along `x_k`, and Gaussian linear-noise fluctuation covariances
`Σ_{k+1} = DF(x_k) Σ_k DF(x_k)' + V_k` for an autonomous well-mixed geometric/staged
Catalyst `SellkeProblem`.

Note: for nonlinear models `x_k` is the deterministic large-`N` mean-field trajectory
(not the exact finite-`N` expectation `E[u_k / N]`), and `state_covs[k+1]` is the
linear-noise approximation to `N * Cov(u_k / N)`.

Fields:
- `species_names::Vector{Symbol}`
- `reaction_ids::Vector{Symbol}`
- `stoichiometry::Matrix{Float64}`: `n_species × n_active_reactions` net stoichiometry matrix
- `steps::Vector{Int}`: `0:K`
- `N::Int`: non-counter epidemiological population size
- `dt::Float64`, `hazard_mode::Symbol`
- `means::Vector{Vector{Float64}}`: deterministic mean-field proportions `x_k` (`length = K + 1`)
- `reaction_means::Vector{Vector{Float64}}`: conditional per-capita reaction increments `μ_r(x_k)` (`length = K`)
- `reaction_covs::Vector{Matrix{Float64}}`: conditional scaled Multinomial reaction innovation covariances `R_k` (`length = K`)
- `innovation_covs::Vector{Matrix{Float64}}`: conditional scaled state innovation covariances `V_k = ν R_k ν'` (`length = K`)
- `state_covs::Vector{Matrix{Float64}}`: linear-noise Gaussian state covariances `Σ_k` (`length = K + 1`)
- `jacobians::Vector{Matrix{Float64}}`: exact analytical mean-field step Jacobians `DF(x_k)` (`length = K`)
- `score_innovation_variance::Union{Nothing, Float64}`: martingale conditional-innovation variance `∑_k w_k' R_k w_k` when `score_weights` is provided
- `score_total_variance::Union{Nothing, Float64}`: linear-noise unconditional variance of `∑_k w_k' ΔN_k / √N` including endogenous state feedback when `score_weights` is provided
"""
struct DiscreteModelMoments
    species_names::Vector{Symbol}
    reaction_ids::Vector{Symbol}
    stoichiometry::Matrix{Float64}
    steps::Vector{Int}
    N::Int
    dt::Float64
    hazard_mode::Symbol
    means::Vector{Vector{Float64}}
    reaction_means::Vector{Vector{Float64}}
    reaction_covs::Vector{Matrix{Float64}}
    innovation_covs::Vector{Matrix{Float64}}
    state_covs::Vector{Matrix{Float64}}
    jacobians::Vector{Matrix{Float64}}
    score_innovation_variance::Union{Nothing, Float64}
    score_total_variance::Union{Nothing, Float64}
end

function Base.show(io::IO, dmm::DiscreteModelMoments)
    print(io, "DiscreteModelMoments(species=", dmm.species_names,
          ", n_rx=", length(dmm.reaction_ids),
          ", K=", length(dmm.steps) - 1,
          ", dt=", dmm.dt, ", mode=:", dmm.hazard_mode, ")")
end

"""
    discrete_model_moments(prob::SellkeProblem, K::Int;
                           dt::Real = 1.0,
                           hazard_mode::Symbol = :exp_survival,
                           score_weights = nothing) -> DiscreteModelMoments

Extract the deterministic discrete mean-field trajectory `x_{k+1} = F(x_k)`, exact
symbolic Jacobians `DF(x_k)`, conditional Multinomial competing-exit innovation
covariances `R_k` / `V_k`, and the linear-noise state fluctuation covariance recursion
`Σ_{k+1} = DF(x_k) Σ_k DF(x_k)' + V_k` directly from a supported autonomous well-mixed
geometric or staged Catalyst `SellkeProblem` (e.g., SIR, SEIR, multi-stage Erlang
`E_1 -> E_2 -> I_1 -> I_2 -> R`, or competing exits `I -> R` / `I -> D`).

Supports both `hazard_mode = :exp_survival` and `hazard_mode = :probability` (matching
`SellkeDiscrete`'s Reed–Frost log-survival `1 - (1 - p)^I` and competing-exit
`1 - ∏ (1 - p_ℓ)` laws), derives autonomous rates directly from `CompiledAutonomousExit`,
excludes declared `counter_species` from `N`, and explicitly rejects non-memoryless dwells
(including unequal-mean exponential `@branch` mixtures), `:rtc` / homodimer reactions,
`@susceptibility` waning kernels, heterogeneity, flows, embedded interventions, structured
`contact` kwargs, and non-`:fresh` initial conditions.

If `score_weights` is provided as a `K × n_active_reactions` matrix (or length-`n_active_reactions`
vector applied at every step), also computes both:
- `score_innovation_variance`: the martingale conditional-innovation variance `∑_k w_k' R_k w_k`, and
- `score_total_variance`: the linear-noise unconditional variance of `∑_k w_k' ΔN_k / √N`
  accounting for endogenous epidemic state feedback.
"""
function discrete_model_moments(prob::SellkeProblem, K::Int;
                                dt::Real = 1.0,
                                hazard_mode::Symbol = :exp_survival,
                                score_weights = nothing)::DiscreteModelMoments
    K >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    dtf = Float64(dt)
    (isfinite(dtf) && dtf > 0.0) || throw(ArgumentError("dt must be finite and > 0; got $dt."))
    hm = hazard_mode === :rate ? :exp_survival : hazard_mode
    (hm === :exp_survival || hm === :probability) ||
        throw(ArgumentError("hazard_mode must be `:exp_survival` (or `:rate`) or `:probability`; got `:$hazard_mode`."))

    ops = _s4_extract_discrete_step_ops(prob, dtf, hm)
    n_sp = ops.n_sp
    n_rx = length(ops.active_rxs)
    N = ops.N
    ν = ops.rx_net
    rx_src = ops.rx_src
    rxs_by_src = ops.rxs_by_src
    eval_q_and_dq! = ops.eval_q_and_dq!

    # Parse optional explicit score weights (K × n_rx)
    W_mat = if score_weights === nothing
        nothing
    elseif score_weights isa AbstractVector
        length(score_weights) == n_rx ||
            throw(ArgumentError("score_weights vector length $(length(score_weights)) != n_active_reactions ($n_rx)."))
        wv = Float64.(collect(score_weights))
        all(isfinite, wv) || throw(ArgumentError("score_weights must be finite."))
        repeat(reshape(wv, 1, n_rx), K, 1)
    elseif score_weights isa AbstractMatrix
        size(score_weights) == (K, n_rx) ||
            throw(ArgumentError("score_weights matrix size $(size(score_weights)) != (K=$K, n_active_reactions=$n_rx)."))
        wm = Float64.(score_weights)
        all(isfinite, wm) || throw(ArgumentError("score_weights must be finite."))
        wm
    else
        throw(ArgumentError("score_weights must be `nothing`, a length-$n_rx vector, or a ($K × $n_rx) matrix."))
    end

    x = Float64[Float64(prob.u0[j]) / Float64(N) for j in 1:n_sp]
    means = Vector{Vector{Float64}}(undef, K + 1)
    rx_means = Vector{Vector{Float64}}(undef, K)
    rx_covs = Vector{Matrix{Float64}}(undef, K)
    innov_covs = Vector{Matrix{Float64}}(undef, K)
    state_covs = Vector{Matrix{Float64}}(undef, K + 1)
    jacs = Vector{Matrix{Float64}}(undef, K)

    means[1] = copy(x)
    Σ = zeros(Float64, n_sp, n_sp)
    state_covs[1] = copy(Σ)

    # Augmented (Z_k, Y_k) covariance state for score projection when W_mat !== nothing
    score_innov_var = W_mat === nothing ? nothing : 0.0
    cov_ZY = zeros(Float64, n_sp)
    var_Y = 0.0

    q_buf = Vector{Float64}(undef, n_rx)
    dq_dx = Matrix{Float64}(undef, n_rx, n_sp)

    for k in 1:K
        eval_q_and_dq!(q_buf, dq_dx, x)
        μ_r = Vector{Float64}(undef, n_rx)
        @inbounds for r in 1:n_rx
            μ_r[r] = x[rx_src[r]] * q_buf[r]
        end

        # Conditional Multinomial competing-exit scaled reaction innovation covariance R_k
        R_k = zeros(Float64, n_rx, n_rx)
        @inbounds for s in 1:n_sp
            xs = x[s]
            xs > 0.0 || continue
            idxs = rxs_by_src[s]
            for a in idxs
                qa = q_buf[a]
                R_k[a, a] += xs * qa * (1.0 - qa)
                for b in idxs
                    b == a && continue
                    R_k[a, b] -= xs * qa * q_buf[b]
                end
            end
        end
        V_k = ν * R_k * transpose(ν)

        # G12: Exact analytical Jacobian J_μ[r, j] = δ_{src,j} q_r + x_src * ∂q_r/∂x_j and DF = I + ν * J_μ
        J_μ = zeros(Float64, n_rx, n_sp)
        @inbounds for r in 1:n_rx
            s_r = rx_src[r]
            xs = x[s_r]
            for j in 1:n_sp
                J_μ[r, j] = (s_r == j ? q_buf[r] : 0.0) + xs * dq_dx[r, j]
            end
        end
        DF = Matrix{Float64}(LinearAlgebra.I, n_sp, n_sp) .+ ν * J_μ

        if W_mat !== nothing
            wk = vec(@view W_mat[k, :])
            wRw = LinearAlgebra.dot(wk, R_k * wk)
            score_innov_var += wRw

            g_k = vec(transpose(J_μ) * wk)
            cov_Z_eta = ν * (R_k * wk)
            var_Y_new = var_Y + 2.0 * LinearAlgebra.dot(g_k, cov_ZY) +
                        LinearAlgebra.dot(g_k, Σ * g_k) + wRw
            cov_ZY_new = DF * (cov_ZY .+ Σ * g_k) .+ cov_Z_eta
            var_Y = max(0.0, var_Y_new)
            cov_ZY = cov_ZY_new
        end

        Σ = DF * Σ * transpose(DF) .+ V_k
        Σ = 0.5 .* (Σ .+ transpose(Σ))
        x = x .+ ν * μ_r

        rx_means[k] = μ_r
        rx_covs[k] = R_k
        innov_covs[k] = V_k
        jacs[k] = DF
        means[k + 1] = copy(x)
        state_covs[k + 1] = copy(Σ)
    end

    score_tot_var = W_mat === nothing ? nothing : max(0.0, var_Y)
    return DiscreteModelMoments(ops.species_names, ops.reaction_ids, ν,
                                collect(0:K), N, dtf, hm,
                                means, rx_means, rx_covs, innov_covs, state_covs, jacs,
                                score_innov_var, score_tot_var)
end
