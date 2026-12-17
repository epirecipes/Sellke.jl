# ===========================================================================
# Composable Time-Varying Interventions (inspired by CategoricalInterventions.jl)
# ===========================================================================
#
# Provides typed parameter-span & state-pulse atoms (`scale_param`, `set_param`,
# `add_param`, `cap_param`, `floor_param`, `transfer_pop`, `pulse_pop`),
# algebraic overlap composition & conflict detection (`InterventionConflictError`),
# epoch normalization (`epochize`), `lift_interventions` transport for stratified
# models, and lowering into `ScheduledIntervention` events.

"""
    AbstractInterventionSupport

Temporal support of an `InterventionAtom`: either `TimeSpan(lo, hi)` (half-open `[lo, hi)`,
including permanent parameter steps via `TimeSpan(t, Inf)`) or `TimeInstant(t)` (instantaneous
state pulse at `t`).
"""
abstract type AbstractInterventionSupport end

struct TimeSpan <: AbstractInterventionSupport
    lo::Float64
    hi::Float64
    function TimeSpan(lo::Real, hi::Real)
        l = Float64(lo)
        h = Float64(hi)
        l == 0.0 && (l = 0.0)
        h == 0.0 && (h = 0.0)
        (isfinite(l) && h > l) ||
            throw(ArgumentError("TimeSpan requires finite lo and hi > lo; got ($lo, $hi)."))
        return new(l, h)
    end
end

struct TimeInstant <: AbstractInterventionSupport
    t::Float64
    function TimeInstant(t::Real)
        tv = Float64(t)
        tv == 0.0 && (tv = 0.0)
        isfinite(tv) || throw(ArgumentError("TimeInstant requires finite time; got $t."))
        return new(tv)
    end
end

_to_span(s::TimeSpan) = s
_to_span(t::Tuple{<:Real, <:Real}) = TimeSpan(t[1], t[2])
_to_span(r::AbstractRange{<:Real}) = TimeSpan(first(r), last(r))
_to_span(p::Pair{<:Real, <:Real}) = TimeSpan(p.first, p.second)
_to_span(x) = throw(ArgumentError("Expected `during = (lo, hi)` or `TimeSpan(lo, hi)`; got `$x`."))

"""
    AbstractInterventionEffect

Algebraic effect applied to a parameter or population compartment.
"""
abstract type AbstractInterventionEffect end

struct ScaleEffect <: AbstractInterventionEffect
    factor::Float64
    function ScaleEffect(f::Real)
        fv = Float64(f)
        (isfinite(fv) && fv >= 0.0) || throw(ArgumentError("ScaleEffect factor must be finite >= 0; got $f."))
        return new(fv)
    end
end

struct SetEffect <: AbstractInterventionEffect
    value::Float64
    function SetEffect(v::Real)
        vv = Float64(v)
        isfinite(vv) || throw(ArgumentError("SetEffect value must be finite; got $v."))
        return new(vv)
    end
end

struct AddEffect <: AbstractInterventionEffect
    delta::Float64
    function AddEffect(d::Real)
        dv = Float64(d)
        isfinite(dv) || throw(ArgumentError("AddEffect delta must be finite; got $d."))
        return new(dv)
    end
end

struct CapEffect <: AbstractInterventionEffect
    limit::Float64
    function CapEffect(l::Real)
        lv = Float64(l)
        isfinite(lv) || throw(ArgumentError("CapEffect limit must be finite; got $l."))
        return new(lv)
    end
end

struct FloorEffect <: AbstractInterventionEffect
    limit::Float64
    function FloorEffect(l::Real)
        lv = Float64(l)
        isfinite(lv) || throw(ArgumentError("FloorEffect limit must be finite; got $l."))
        return new(lv)
    end
end

struct TransferEffect <: AbstractInterventionEffect
    to::Symbol
    amount::Int
    strict::Bool
    function TransferEffect(to::Symbol, amount::Integer, strict::Bool = false)
        a = Int(amount)
        a >= 0 || throw(ArgumentError("TransferEffect amount must be >= 0; got $amount."))
        return new(to, a, strict)
    end
end

struct PulseAddEffect <: AbstractInterventionEffect
    amount::Int
    function PulseAddEffect(amount::Integer)
        a = Int(amount)
        a >= 0 || throw(ArgumentError("PulseAddEffect amount must be >= 0; got $amount."))
        return new(a)
    end
end

"""
    StatePulse

Instantaneous discrete state edit executed at a scheduled intervention time:
- `kind === :transfer`: move `amount` individuals from `source` to `dest` (`strict` rejects `u[source] < amount`, otherwise clamps to `min(amount, u[source])`)
- `kind === :add`: import `amount` fresh individuals into `dest`
"""
struct StatePulse
    kind::Symbol
    source::Union{Nothing, Symbol}
    dest::Symbol
    amount::Int
    strict::Bool
    function StatePulse(kind::Symbol, source::Union{Nothing, Symbol},
                        dest::Symbol, amount::Int, strict::Bool)
        (kind === :transfer || kind === :add) ||
            throw(ArgumentError("StatePulse `kind` must be `:transfer` or `:add`; got `$kind`."))
        amount >= 0 ||
            throw(ArgumentError("StatePulse `amount` must be >= 0; got $amount."))
        if kind === :transfer
            source !== nothing ||
                throw(ArgumentError("StatePulse with `kind = :transfer` requires a non-nothing `source` species."))
        else
            source === nothing ||
                throw(ArgumentError("StatePulse with `kind = :add` requires `source = nothing`; got `$source`."))
        end
        return new(kind, source, dest, amount, strict)
    end
end

"""
    InterventionAtom

Single named intervention edit targeting a parameter (`:parameter`) or species (`:state`).
"""
struct InterventionAtom
    id::Symbol
    target::Symbol
    kind::Symbol   # :parameter or :state
    support::AbstractInterventionSupport
    effect::AbstractInterventionEffect
    carry_autonomous::Bool
end

const _INTERVENTION_ID_COUNTER = Threads.Atomic{Int}(0)
function _auto_iv_id(prefix::Symbol, target::Symbol)::Symbol
    c = Threads.atomic_add!(_INTERVENTION_ID_COUNTER, 1) + 1
    return Symbol(prefix, :_, target, :_, c)
end

"""
    scale_param(target::Symbol, factor::Real; during, carry_autonomous = false, id = nothing)

Multiply parameter `target` by `factor` on the half-open time span `during = (lo, hi)`
(or `TimeSpan(lo, hi)`), restoring baseline automatically at `hi`. Overlapping `scale_param`
atoms on the same parameter compose multiplicatively (`f1 * f2`).
"""
function scale_param(target::Symbol, factor::Real;
                     during,
                     carry_autonomous::Bool = false,
                     id::Union{Nothing, Symbol} = nothing)
    aid = id === nothing ? _auto_iv_id(:scale, target) : id
    return InterventionAtom(aid, target, :parameter, _to_span(during), ScaleEffect(factor), carry_autonomous)
end

"""
    set_param(target::Symbol, value::Real; during = nothing, at = nothing,
              carry_autonomous = false, id = nothing)

Assign parameter `target = value` over a bounded span `during = (lo, hi)` (restoring baseline
at `hi`) or permanently from `at = t` onward (`TimeSpan(t, Inf)`).
"""
function set_param(target::Symbol, value::Real;
                   during = nothing,
                   at = nothing,
                   carry_autonomous::Bool = false,
                   id::Union{Nothing, Symbol} = nothing)
    (during === nothing) == (at === nothing) &&
        throw(ArgumentError("set_param requires exactly one of `during = (lo, hi)` or `at = t`."))
    sup = during !== nothing ? _to_span(during) : TimeSpan(Float64(at), Inf)
    aid = id === nothing ? _auto_iv_id(:set, target) : id
    return InterventionAtom(aid, target, :parameter, sup, SetEffect(value), carry_autonomous)
end

"""
    add_param(target::Symbol, delta::Real; during, carry_autonomous = false, id = nothing)

Add `delta` to parameter `target` on `during = (lo, hi)`. Overlapping `add_param` atoms
compose additively (`d1 + d2`).
"""
function add_param(target::Symbol, delta::Real;
                   during,
                   carry_autonomous::Bool = false,
                   id::Union{Nothing, Symbol} = nothing)
    aid = id === nothing ? _auto_iv_id(:add, target) : id
    return InterventionAtom(aid, target, :parameter, _to_span(during), AddEffect(delta), carry_autonomous)
end

"""
    cap_param(target::Symbol, limit::Real; during, carry_autonomous = false, id = nothing)

Bound parameter `target` above by `limit` (`min(val, limit)`) on `during = (lo, hi)`.
"""
function cap_param(target::Symbol, limit::Real;
                   during,
                   carry_autonomous::Bool = false,
                   id::Union{Nothing, Symbol} = nothing)
    aid = id === nothing ? _auto_iv_id(:cap, target) : id
    return InterventionAtom(aid, target, :parameter, _to_span(during), CapEffect(limit), carry_autonomous)
end

"""
    floor_param(target::Symbol, limit::Real; during, carry_autonomous = false, id = nothing)

Bound parameter `target` below by `limit` (`max(val, limit)`) on `during = (lo, hi)`.
"""
function floor_param(target::Symbol, limit::Real;
                     during,
                     carry_autonomous::Bool = false,
                     id::Union{Nothing, Symbol} = nothing)
    aid = id === nothing ? _auto_iv_id(:floor, target) : id
    return InterventionAtom(aid, target, :parameter, _to_span(during), FloorEffect(limit), carry_autonomous)
end

"""
    transfer_pop(pair::Pair{Symbol, Symbol}, amount::Integer; at, strict = false, id = nothing)

Conservative instantaneous transfer of `amount` individuals from `pair.first` to `pair.second`
at time `at` (e.g., `transfer_pop(:S => :R, 50; at = 15.0)` for pulse vaccination).
If `strict = false` (default), clamps safely to `min(amount, u[from])`.
"""
function transfer_pop(pair::Pair{Symbol, Symbol}, amount::Integer;
                      at::Real,
                      strict::Bool = false,
                      id::Union{Nothing, Symbol} = nothing)
    from, to = pair
    aid = id === nothing ? _auto_iv_id(:transfer, Symbol(from, :_, to)) : id
    return InterventionAtom(aid, from, :state, TimeInstant(at), TransferEffect(to, amount, strict), false)
end

"""
    pulse_pop(species::Symbol, amount::Integer; at, id = nothing)

Instantaneous importation / seeding pulse adding `amount` fresh individuals into `species`
at time `at` (e.g., `pulse_pop(:I, 5; at = 20.0)`).
"""
function pulse_pop(species::Symbol, amount::Integer;
                   at::Real,
                   id::Union{Nothing, Symbol} = nothing)
    aid = id === nothing ? _auto_iv_id(:pulse, species) : id
    return InterventionAtom(aid, species, :state, TimeInstant(at), PulseAddEffect(amount), false)
end

"""
    InterventionConflictError

Raised when two overlapping `InterventionAtom`s on the same parameter cannot be combined
under `:algebra` (e.g., conflicting `set_param` assignments on an overlapping time span).
"""
struct InterventionConflictError <: Exception
    atom1::Symbol
    atom2::Symbol
    target::Symbol
    overlap::Tuple{Float64, Float64}
    message::String
end

function Base.showerror(io::IO, e::InterventionConflictError)
    print(io, "InterventionConflictError on `:$(e.target)` over [$(e.overlap[1]), $(e.overlap[2])): ",
          "`$(e.atom1)` conflicts with `$(e.atom2)` — $(e.message)")
end

function _span_overlap(a::TimeSpan, b::TimeSpan)
    lo = max(a.lo, b.lo)
    hi = min(a.hi, b.hi)
    return hi > lo ? (lo, hi) : nothing
end

function _check_param_overlap(a1::InterventionAtom, a2::InterventionAtom, policy::Symbol)
    policy === :latest_wins && return nothing
    (a1.kind === :parameter && a2.kind === :parameter && a1.target === a2.target) || return nothing
    ov = _span_overlap(a1.support::TimeSpan, a2.support::TimeSpan)
    ov === nothing && return nothing
    e1, e2 = a1.effect, a2.effect
    # Partial commutative monoid compatibility rules (CategoricalInterventions.jl Affine/PCM algebra):
    # - Scale + Scale -> multiplicative; Add + Add -> additive; Cap + Cap -> min; Floor + Floor -> max
    # - Set + Scale (or Set + Add / Cap / Floor) -> Affine ("set once, then scale/modify")
    # - Set + Set with DIFFERENT values -> conflict!
    if e1 isa SetEffect && e2 isa SetEffect
        if e1.value != e2.value
            throw(InterventionConflictError(
                a1.id, a2.id, a1.target, ov,
                "overlapping absolute assignments ($(e1.value) vs $(e2.value)). Pass `conflict_policy = :latest_wins` to resolve by order."
            ))
        end
    elseif (e1 isa ScaleEffect && e2 isa AddEffect) || (e1 isa AddEffect && e2 isa ScaleEffect)
        throw(InterventionConflictError(
            a1.id, a2.id, a1.target, ov,
            "overlapping ScaleEffect and AddEffect do not commute. Pass `conflict_policy = :latest_wins` or split spans."
        ))
    elseif e1 isa FloorEffect && e2 isa CapEffect && e1.limit > e2.limit
        throw(InterventionConflictError(
            a1.id, a2.id, a1.target, ov,
            "FloorEffect($(e1.limit)) exceeds CapEffect($(e2.limit)) (empty feasible interval)."
        ))
    elseif e1 isa CapEffect && e2 isa FloorEffect && e2.limit > e1.limit
        throw(InterventionConflictError(
            a1.id, a2.id, a1.target, ov,
            "FloorEffect($(e2.limit)) exceeds CapEffect($(e1.limit)) (empty feasible interval)."
        ))
    end
    return nothing
end

"""
    InterventionProgram(atoms; conflict_policy = :algebra)

Validated, composable program of `InterventionAtom`s (parameter spans and instantaneous
population pulses). Checks algebraic overlap compatibility under `conflict_policy = :algebra`
(default) or applies order-dependent resolution under `conflict_policy = :latest_wins`.
"""
struct InterventionProgram
    atoms::Vector{InterventionAtom}
    conflict_policy::Symbol
    function InterventionProgram(atoms::AbstractVector{<:InterventionAtom};
                                 conflict_policy::Symbol = :algebra)
        conflict_policy in (:algebra, :latest_wins) ||
            throw(ArgumentError("Unsupported conflict_policy `:$conflict_policy`; expected `:algebra` or `:latest_wins`."))
        vec = collect(InterventionAtom, atoms)
        seen_ids = Set{Symbol}()
        for a in vec
            if a.id !== :anon
                a.id in seen_ids &&
                    throw(ArgumentError("Duplicate InterventionAtom id `:$(a.id)` in InterventionProgram."))
                push!(seen_ids, a.id)
            end
        end
        for i in 1:length(vec)
            for j in (i + 1):length(vec)
                _check_param_overlap(vec[i], vec[j], conflict_policy)
            end
        end
        return new(vec, conflict_policy)
    end
end

InterventionProgram(; conflict_policy::Symbol = :algebra) =
    InterventionProgram(InterventionAtom[]; conflict_policy = conflict_policy)

"""
    compose_interventions(p1::InterventionProgram, p2::InterventionProgram;
                          conflict_policy = nothing) -> InterventionProgram

Compose two `InterventionProgram`s, verifying algebraic conflict-freeness across all atoms.
"""
function compose_interventions(p1::InterventionProgram, p2::InterventionProgram;
                               conflict_policy::Union{Nothing, Symbol} = nothing)
    pol = if conflict_policy !== nothing
        conflict_policy
    elseif p1.conflict_policy === p2.conflict_policy
        p1.conflict_policy
    else
        throw(ArgumentError("Cannot compose InterventionPrograms with mismatched conflict policies (`:$(p1.conflict_policy)` vs `:$(p2.conflict_policy)`) without an explicit `conflict_policy = ...` keyword."))
    end
    return InterventionProgram(vcat(p1.atoms, p2.atoms); conflict_policy = pol)
end

"""
    @interventions [policy] begin
        lockdown    = scale_param(:β, 0.5; during = (10.0, 30.0))
        antiviral   = set_param(:μ_I, 4.0; during = (15.0, 35.0), carry_autonomous = true)
        vaccination = transfer_pop(:S => :R, 50; at = 15.0)
    end

Declarative block macro for building a validated `InterventionProgram` (matching
`CategoricalInterventions.jl`'s `@interventions` style). Each `name = call(...)`
assignment sets `id = :name`. Optionally pass `:latest_wins` (or `conflict_policy = :latest_wins`)
before the `begin ... end` block.
"""
macro interventions(block)
    block isa Expr && block.head === :block ||
        error("@interventions expects a `begin ... end` block.")
    return _build_interventions_expr(Any[a for a in block.args])
end

macro interventions(policy_arg, block)
    block isa Expr && block.head === :block ||
        error("@interventions expects a `begin ... end` block as its last argument.")
    pol = if policy_arg isa QuoteNode
        policy_arg
    elseif policy_arg isa Expr && policy_arg.head === :(=) && policy_arg.args[1] === :conflict_policy
        esc(policy_arg.args[2])
    else
        esc(policy_arg)
    end
    return _build_interventions_expr(Any[a for a in block.args]; conflict_policy = pol)
end

"""
    epochize(prog::InterventionProgram) -> (epochs, pulses)

Normalize `prog` into non-overlapping time epochs `(lo, hi, active_param_atoms)` on which
the active parameter-edit set is constant, plus sorted instantaneous state pulses `(t, atoms)`.
"""
function epochize(prog::InterventionProgram)
    param_atoms = InterventionAtom[a for a in prog.atoms if a.kind === :parameter]
    state_atoms = InterventionAtom[a for a in prog.atoms if a.kind === :state]

    pts = Float64[]
    for a in param_atoms
        sp = a.support::TimeSpan
        push!(pts, sp.lo)
        isfinite(sp.hi) && push!(pts, sp.hi)
    end
    sort!(unique!(pts))

    epochs = NamedTuple{(:lo, :hi, :atoms), Tuple{Float64, Float64, Vector{InterventionAtom}}}[]
    for k in eachindex(pts)
        lo = pts[k]
        hi = k < length(pts) ? pts[k + 1] : Inf
        active = InterventionAtom[
            a for a in param_atoms if (a.support::TimeSpan).lo <= lo && (a.support::TimeSpan).hi >= hi
        ]
        push!(epochs, (lo = lo, hi = hi, atoms = active))
    end

    # Group state pulses by exact timestamp
    pulse_times = sort!(unique!(Float64[(a.support::TimeInstant).t for a in state_atoms]))
    pulses = NamedTuple{(:t, :atoms), Tuple{Float64, Vector{InterventionAtom}}}[]
    for pt in pulse_times
        pas = InterventionAtom[a for a in state_atoms if (a.support::TimeInstant).t == pt]
        push!(pulses, (t = pt, atoms = pas))
    end
    return (epochs = epochs, pulses = pulses)
end

@inline function _two_sum(a::Float64, b::Float64)
    s = a + b
    bv = s - a
    err = (a - (s - bv)) + (b - bv)
    return s, err
end

function _shewchuk_compress(vals::Vector{Float64}, shift::Int)::Tuple{Bool, Vector{Float64}}
    expan = Float64[]
    for raw in vals
        q = shift == 0 ? raw : ldexp(raw, shift)
        q == 0.0 && continue
        k = 1
        @inbounds for i in 1:length(expan)
            q, h = _two_sum(q, expan[i])
            if !isfinite(q) || !isfinite(h)
                return (false, expan)
            end
            if h != 0.0
                expan[k] = h
                k += 1
            end
        end
        resize!(expan, k - 1)
        if q != 0.0
            push!(expan, q)
        end
    end
    n = length(expan)
    if n > 1
        q = expan[n]
        bottom = n
        for i in (n - 1):-1:1
            q, h = _two_sum(q, expan[i])
            if !isfinite(q) || !isfinite(h)
                return (false, expan)
            end
            if h != 0.0
                expan[bottom] = q
                bottom -= 1
                q = h
            end
        end
        expan[bottom] = q
        top = 1
        for i in (bottom + 1):n
            q, h = _two_sum(expan[i], q)
            if !isfinite(q) || !isfinite(h)
                return (false, expan)
            end
            if h != 0.0
                expan[top] = h
                top += 1
            end
        end
        expan[top] = q
        resize!(expan, top)
    end
    return (true, expan)
end

function _exact_sum_f64(vals::Vector{Float64})::Float64
    isempty(vals) && return 0.0
    if any(!isfinite, vals)
        s = 0.0
        for x in vals
            s += x
        end
        return s
    end
    ok0, expan0 = _shewchuk_compress(vals, 0)
    if ok0
        isempty(expan0) && return 0.0
        res = 0.0
        for x in expan0
            res += x
        end
        isfinite(res) && return res
    end
    # R24-M16: When shift=0 overflows, split into large (|x| >= 1e-200) and small (|x| < 1e-200)
    # so the -64 overflow retry never flushes subnormal terms before large terms cancel.
    large = Float64[]
    small = Float64[]
    for x in vals
        ax = abs(x)
        if ax >= 1e-200
            push!(large, x)
        elseif ax > 0.0
            push!(small, x)
        end
    end
    ok_l, expan_l = _shewchuk_compress(large, -64)
    if ok_l
        combined = Float64[]
        all_finite_l = true
        for x in expan_l
            xr = ldexp(x, 64)
            if !isfinite(xr)
                all_finite_l = false
                break
            end
            push!(combined, xr)
        end
        if all_finite_l
            append!(combined, small)
            ok_c, expan_c = _shewchuk_compress(combined, 0)
            if ok_c
                isempty(expan_c) && return 0.0
                res_c = 0.0
                for x in expan_c
                    res_c += x
                end
                isfinite(res_c) && return res_c
            end
        else
            res_l = 0.0
            for x in expan_l
                res_l += x
            end
            return ldexp(res_l, 64)
        end
    end
    s = 0.0
    for x in vals
        s += x
    end
    return s
end

function _apply_param_atoms_to_value(base_val::Float64, atoms::Vector{InterventionAtom},
                                     policy::Symbol)::Float64
    isempty(atoms) && return base_val
    if policy === :latest_wins
        v = base_val
        for a in atoms
            e = a.effect
            if e isa SetEffect
                v = e.value
            elseif e isa ScaleEffect
                v *= e.factor
            elseif e isa AddEffect
                v += e.delta
            elseif e isa CapEffect
                v = min(v, e.limit)
            elseif e isa FloorEffect
                v = max(v, e.limit)
            end
        end
        return v
    end
    # Canonical Affine/PCM normal form: Set (if any) -> Scale product / Add sum -> Floor/Cap
    v = base_val
    for a in atoms
        if a.effect isa SetEffect
            v = a.effect.value
        end
    end
    # Exponent-scaled multiplication of base value `v` and all ScaleEffect factors prevents
    # intermediate underflow/overflow (e.g., 1e300 * 1e-200 * 1e-200 == 1e-100).
    add_terms = Float64[]
    has_scale = false
    for a in atoms
        if a.effect isa ScaleEffect
            has_scale = true
        elseif a.effect isa AddEffect
            push!(add_terms, a.effect.delta)
        end
    end
    if has_scale
        if v == 0.0
            v = 0.0
        elseif !isfinite(v)
            scale_prod = 1.0
            for a in atoms
                if a.effect isa ScaleEffect
                    scale_prod *= a.effect.factor
                end
            end
            v = v * scale_prod
        else
            m_acc, e_acc = frexp(v)
            zero_scale = false
            for a in atoms
                if a.effect isa ScaleEffect
                    fac = a.effect.factor
                    if fac == 0.0
                        zero_scale = true
                        break
                    elseif !isfinite(fac)
                        m_acc *= fac
                        e_acc = 0
                    else
                        mf, ef = frexp(fac)
                        m_acc *= mf
                        e_acc += ef
                        if isfinite(m_acc) && m_acc != 0.0
                            m_acc, e_adj = frexp(m_acc)
                            e_acc += e_adj
                        end
                    end
                end
            end
            v = zero_scale ? 0.0 : ldexp(m_acc, e_acc)
        end
    end
    if !isempty(add_terms)
        push!(add_terms, v)
        v = _exact_sum_f64(add_terms)
    end
    for a in atoms
        if a.effect isa FloorEffect
            v = max(v, a.effect.limit)
        end
    end
    for a in atoms
        if a.effect isa CapEffect
            v = min(v, a.effect.limit)
        end
    end
    return v
end

"""
    compile_interventions(prog::InterventionProgram, base_p_sym::Dict{Symbol, Float64}) -> Vector{ScheduledIntervention}

Lower an `InterventionProgram` into a sorted vector of `ScheduledIntervention` events
(automatically restoring baseline parameter values at span endpoints and bundling any
instantaneous `StatePulse`s at matching timestamps).
"""
function compile_interventions(prog::InterventionProgram,
                               base_p_sym::AbstractDict{Symbol, <:Real})
    epochs, pulses = epochize(prog)
    touched_params = sort!(unique!(Symbol[a.target for a in prog.atoms if a.kind === :parameter]))
    for tp in touched_params
        haskey(base_p_sym, tp) ||
            throw(ArgumentError("InterventionProgram targets unknown parameter `:$tp` (available: $(sort!(collect(keys(base_p_sym)))))."))
    end

    # Collect all distinct change-point timestamps (epoch starts + pulse instants)
    epoch_by_t = Dict{Float64, Vector{InterventionAtom}}()
    for ep in epochs
        epoch_by_t[ep.lo] = ep.atoms
    end
    pulse_by_t = Dict{Float64, Vector{InterventionAtom}}()
    for pl in pulses
        pulse_by_t[pl.t] = pl.atoms
    end
    all_ts = sort!(unique!(vcat(collect(keys(epoch_by_t)), collect(keys(pulse_by_t)))))

    # Track per-(timestamp, target) whether an atom with carry_autonomous = true started or ended at t
    carry_targets_at_t = Dict{Float64, Set{Symbol}}()
    for a in prog.atoms
        if a.kind === :parameter && a.carry_autonomous
            sp = a.support::TimeSpan
            push!(get!(carry_targets_at_t, sp.lo, Set{Symbol}()), a.target)
            isfinite(sp.hi) && push!(get!(carry_targets_at_t, sp.hi, Set{Symbol}()), a.target)
        end
    end

    out = ScheduledIntervention[]
    grouped_atoms = Dict{Symbol, Vector{InterventionAtom}}()
    empty_atoms = InterventionAtom[]
    for tk in all_ts
        carry_ups = Pair{Symbol, Float64}[]
        noncarry_ups = Pair{Symbol, Float64}[]
        ct_set = get(carry_targets_at_t, tk, nothing)
        if haskey(epoch_by_t, tk)
            act = epoch_by_t[tk]
            empty!(grouped_atoms)
            for a in act
                v_list = get!(grouped_atoms, a.target) do
                    InterventionAtom[]
                end
                push!(v_list, a)
            end
            for tp in touched_params
                tp_atoms = get(grouped_atoms, tp, empty_atoms)
                new_val = _apply_param_atoms_to_value(Float64(base_p_sym[tp]), tp_atoms, prog.conflict_policy)
                if ct_set !== nothing && (tp in ct_set)
                    push!(carry_ups, tp => new_val)
                else
                    push!(noncarry_ups, tp => new_val)
                end
            end
        end
        spulses = StatePulse[]
        if haskey(pulse_by_t, tk)
            for pa in pulse_by_t[tk]
                eff = pa.effect
                if eff isa TransferEffect
                    push!(spulses, StatePulse(:transfer, pa.target, eff.to, eff.amount, eff.strict))
                elseif eff isa PulseAddEffect
                    push!(spulses, StatePulse(:add, nothing, pa.target, eff.amount, false))
                end
            end
        end
        if !isempty(carry_ups) && !isempty(noncarry_ups)
            # Apply carry_autonomous updates first so only their targeted compartments rescale in-flight dwells,
            # then apply non-carry parameter updates (and any state pulses) without rescaling.
            push!(out, ScheduledIntervention(tk, carry_ups, true, StatePulse[]))
            push!(out, ScheduledIntervention(tk, noncarry_ups, false, spulses))
        elseif !isempty(carry_ups)
            push!(out, ScheduledIntervention(tk, carry_ups, true, spulses))
        else
            push!(out, ScheduledIntervention(tk, noncarry_ups, false, spulses))
        end
    end
    return out
end

"""
    lift_interventions(prog::InterventionProgram, target_map::AbstractDict{Symbol, <:AbstractVector{Symbol}}; split_counts::Bool = true) -> InterventionProgram

Transport an `InterventionProgram` defined on a base model onto a stratified model
(inspired by `CategoricalInterventions.jl`'s `lift`), expanding each target `k` mapped in
`target_map` into one atom per stratum target. By default (`split_counts = true`), integer
`TransferEffect` (`transfer_pop`) and `PulseAddEffect` (`pulse_pop`) amounts are split evenly
across the mapped strata; pass `split_counts = false` to copy the full count to each mapped stratum.
"""
function lift_interventions(prog::InterventionProgram,
                            target_map::AbstractDict{Symbol, <:AbstractVector{Symbol}};
                            split_counts::Bool = true)
    lifted = InterventionAtom[]
    for a in prog.atoms
        targets = get(target_map, a.target, Symbol[a.target])
        K = length(targets)
        for (idx, t_new) in enumerate(targets)
            new_id = (K == 1 || a.id === :anon) ? a.id : Symbol(a.id, :_, t_new)
            eff = a.effect
            if eff isa TransferEffect
                dests = get(target_map, eff.to, Symbol[eff.to])
                (length(dests) == K || length(dests) == 1) ||
                    throw(ArgumentError("lift_interventions: TransferEffect `:$(a.target) => :$(eff.to)` maps source to $K target(s) but destination to $(length(dests)) target(s) (expected 1 or $K)."))
                d_new = length(dests) == K ? dests[idx] : dests[1]
                amt = split_counts ? div(eff.amount, K) + (idx <= rem(eff.amount, K) ? 1 : 0) : eff.amount
                eff = TransferEffect(d_new, amt, eff.strict)
            elseif eff isa PulseAddEffect && split_counts
                amt = div(eff.amount, K) + (idx <= rem(eff.amount, K) ? 1 : 0)
                eff = PulseAddEffect(amt)
            end
            push!(lifted, InterventionAtom(new_id, t_new, a.kind, a.support, eff, a.carry_autonomous))
        end
    end
    return InterventionProgram(lifted; conflict_policy = prog.conflict_policy)
end

function explain(prog::InterventionProgram; io::IO = stdout)
    epochs, pulses = epochize(prog)
    println(io, "Sellke InterventionProgram ($(length(prog.atoms)) atom(s), policy = :$(prog.conflict_policy))")
    if !isempty(epochs)
        println(io, "  Parameter epochs:")
        for ep in epochs
            hi_s = isfinite(ep.hi) ? string(ep.hi) : "∞"
            if isempty(ep.atoms)
                println(io, "    [", ep.lo, ", ", hi_s, ") : (baseline restored)")
            else
                desc = join(["$(a.id)($(a.target): $(a.effect))" for a in ep.atoms], ", ")
                println(io, "    [", ep.lo, ", ", hi_s, ") : ", desc)
            end
        end
    end
    if !isempty(pulses)
        println(io, "  State pulses:")
        for pl in pulses
            desc = join(["$(a.id)($(a.target): $(a.effect))" for a in pl.atoms], ", ")
            println(io, "    t = ", pl.t, " : ", desc)
        end
    end
    return nothing
end
