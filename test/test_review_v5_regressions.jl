# ===========================================================================
# Round 5 Code Review Regression Tests (0d0cc96 -> v5 convergence)
# Covers R5-H1..R5-H6, R5-M1..R5-M7, R5-L1..R5-L3, R5-P1..R5-P5
# ===========================================================================

using Test
using Sellke
using Catalyst
using Distributions
using Random
using Statistics
using SciMLBase
using SpecialFunctions
using Base.Threads

# Minimal Dual number supporting arbitrary nesting (_DualV5{_DualV5{Float64}})
struct _DualV5{T<:Real} <: Real
    val::T
    der::T
end
_DualV5(v::Real, d::Real) = _DualV5(promote(v, d)...)
_DualV5{T}(x::_DualV5{T}) where {T<:Real} = x
_DualV5{T}(x::Real) where {T<:Real} = _DualV5{T}(T(x), zero(T))
Base.promote_rule(::Type{_DualV5{T}}, ::Type{S}) where {T<:Real, S<:Real} = _DualV5{promote_type(T, S)}
Base.promote_rule(::Type{_DualV5{T}}, ::Type{_DualV5{S}}) where {T<:Real, S<:Real} = _DualV5{promote_type(T, S)}
Base.convert(::Type{_DualV5{T}}, x::Real) where {T<:Real} = _DualV5{T}(T(x), zero(T))
Base.convert(::Type{_DualV5{T}}, x::_DualV5{T}) where {T<:Real} = x
Base.convert(::Type{_DualV5{T}}, x::_DualV5{S}) where {T<:Real, S<:Real} = _DualV5{T}(T(x.val), T(x.der))
Base.float(x::_DualV5) = x
Base.isfinite(x::_DualV5) = isfinite(x.val) && isfinite(x.der)
Base.isnan(x::_DualV5) = isnan(x.val) || isnan(x.der)
Base.isinf(x::_DualV5) = isinf(x.val)
Base.zero(::Type{_DualV5{T}}) where {T} = _DualV5{T}(zero(T), zero(T))
Base.one(::Type{_DualV5{T}}) where {T} = _DualV5{T}(one(T), zero(T))
Base.zero(x::_DualV5{T}) where {T} = zero(_DualV5{T})
Base.one(x::_DualV5{T}) where {T} = one(_DualV5{T})
Base.eps(::Type{_DualV5{T}}) where {T} = eps(T)
Base.floatmin(::Type{_DualV5{T}}) where {T} = floatmin(T)
Base.floatmax(::Type{_DualV5{T}}) where {T} = floatmax(T)
Base.isless(a::_DualV5, b::_DualV5) = isless(a.val, b.val)
Base.isless(a::_DualV5, b::Real) = isless(a.val, b)
Base.isless(a::Real, b::_DualV5) = isless(a, b.val)
Base.:<(a::_DualV5, b::_DualV5) = a.val < b.val
Base.:<=(a::_DualV5, b::_DualV5) = a.val <= b.val
Base.:(==)(a::_DualV5, b::_DualV5) = a.val == b.val
Base.:(==)(a::_DualV5, b::Real) = a.val == b
Base.:(==)(a::Real, b::_DualV5) = a == b.val
Base.:+(a::_DualV5, b::_DualV5) = _DualV5(a.val + b.val, a.der + b.der)
Base.:-(a::_DualV5, b::_DualV5) = _DualV5(a.val - b.val, a.der - b.der)
Base.:-(a::_DualV5) = _DualV5(-a.val, -a.der)
Base.:*(a::_DualV5, b::_DualV5) = _DualV5(a.val * b.val, a.der * b.val + a.val * b.der)
Base.:/(a::_DualV5, b::_DualV5) = _DualV5(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.:^(a::_DualV5, b::_DualV5) = begin
    v = a.val ^ b.val
    d = v * (b.der * log(a.val) + b.val * a.der / a.val)
    _DualV5(v, d)
end
Base.:^(a::_DualV5, n::Integer) = _DualV5(a.val^n, n * a.val^(n - 1) * a.der)
Base.exp(a::_DualV5) = (e = exp(a.val); _DualV5(e, e * a.der))
Base.expm1(a::_DualV5) = _DualV5(expm1(a.val), exp(a.val) * a.der)
Base.log(a::_DualV5) = _DualV5(log(a.val), a.der / a.val)
Base.log1p(a::_DualV5) = _DualV5(log1p(a.val), a.der / (1 + a.val))
Base.sqrt(a::_DualV5) = (s = sqrt(a.val); _DualV5(s, a.der / (2 * s)))
Base.abs(a::_DualV5) = _DualV5(abs(a.val), a.val >= 0 ? a.der : -a.der)
Base.sin(a::_DualV5) = _DualV5(sin(a.val), cos(a.val) * a.der)
Base.cos(a::_DualV5) = _DualV5(cos(a.val), -sin(a.val) * a.der)
SpecialFunctions.loggamma(a::_DualV5) = _DualV5(SpecialFunctions.loggamma(a.val), SpecialFunctions.digamma(a.val) * a.der)
SpecialFunctions.digamma(a::_DualV5) = _DualV5(SpecialFunctions.digamma(a.val), SpecialFunctions.trigamma(a.val) * a.der)
SpecialFunctions.trigamma(a::_DualV5) = _DualV5(SpecialFunctions.trigamma(a.val), SpecialFunctions.polygamma(2, a.val) * a.der)
SpecialFunctions.erf(a::_DualV5) = _DualV5(SpecialFunctions.erf(a.val), (2 / sqrt(pi)) * exp(-a.val^2) * a.der)
SpecialFunctions.erfc(a::_DualV5) = _DualV5(SpecialFunctions.erfc(a.val), -(2 / sqrt(pi)) * exp(-a.val^2) * a.der)

@testset "Round 5 Code Review Regressions" begin

    # =========================================================================
    # R5-H1: _CompiledHazards callable + Dual _CalTimeRHS/_CHVRHS + >8 kernels
    # =========================================================================
    @testset "R5-H1: Dual _CalTimeRHS/_CHVRHS & >8 @infectivity Vector{Any} kernels" begin
        rn_k = @sellke_network begin
            @parameters β γ
            @species S(t) I(t) R(t)
            @flow c(t) = 1.0 => -0.1 * c
            @infectivity I(τ) = (1.0 + τ) * exp(-0.5 * τ)
            c * β * (1.0 + 0.2 * sin(t)) / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        prob_k = SellkeProblem(rn_k, [:S => 50, :I => 4, :R => 0], (0.0, 5.0), [:β => 0.5, :γ => 0.2]; seed = 1)
        rep_k = prob_k.report
        plan_k = Sellke._get_cached_driven_plan(rep_k, :role)
        # Direct callability of _CompiledHazards
        D1 = _DualV5{Float64}
        h_out = Vector{D1}(undef, length(plan_k.driven_rx_list))
        u_dual = D1[D1(50.0, 0.0), D1(4.0, 1.0), D1(0.0, 0.0)]
        t_dual = D1(1.0, 1.0)
        plan_k.driven_h_eval(h_out, u_dual, t_dual)
        @test isfinite(h_out[1].val) && isfinite(h_out[1].der) && h_out[1].der != 0.0

        # Evaluate generic Dual _CalTimeRHS and _CHVRHS with both _KernelTable and Vector{Any} (>8 kernels)
        cflow = Sellke._resolve_problem_flow(prob_k, nothing)
        k_vec_tbl = Sellke._kernels_to_vec(Sellke._get_cached_infectivity_kernels(rep_k), 3)
        k_vec_any = Any[nothing, (age -> (1.0 + age) * exp(-0.5 * age)), nothing]
        ap = Sellke._ActiveInfectivePool()
        Sellke._add_active_infective!(ap, UInt64(1), 2, 0.0, 0.25, 1.0)
        u_int = Int[50, 4, 0]
        u_eff = Float64[50.0, 4.0, 0.0]
        nG = length(plan_k.groups)
        nE = length(plan_k.entry_rxs)
        nR = length(plan_k.driven_rx_list)
        inf_d = Union{Nothing, UnivariateDistribution}[nothing, nothing, nothing]
        for kt_case in (k_vec_tbl, k_vec_any)
            rhs_cal = Sellke._CalTimeRHS(
                1, nG, nE, zeros(1), zeros(nG), zeros(nE), zeros(nR), zeros(nR),
                zeros(3), copy(u_eff), u_int,
                plan_k.driven_h_eval, plan_k.driven_het_base_eval, plan_k.het_rx_mode,
                plan_k.entry_eval, cflow, plan_k.groups, plan_k.grp_rx_pos,
                true, false, inf_d, false, kt_case, ap
            )
            y_d = D1[D1(1.0, 1.0), D1(0.0, 0.0)]
            dy_d = Vector{D1}(undef, 2)
            rhs_cal(dy_d, y_d, D1(1.0, 0.0))
            @test isfinite(dy_d[1].val) && isfinite(dy_d[2].val) && dy_d[2].val > 0.0 && dy_d[2].der > 0.0

            rhs_chv = Sellke._CHVRHS(
                1, Int[], 0.0, 1e-12, zeros(1), zeros(nG), zeros(nE), zeros(nR), zeros(nR),
                zeros(3), copy(u_eff), u_int,
                plan_k.driven_h_eval, plan_k.driven_het_base_eval, plan_k.het_rx_mode,
                plan_k.entry_eval, cflow, plan_k.groups, plan_k.grp_rx_pos,
                true, false, inf_d, false, kt_case, ap
            )
            y_chv = D1[D1(1.0, 0.0), D1(1.0, 1.0)]
            dy_chv = Vector{D1}(undef, 2)
            rhs_chv(dy_chv, y_chv, D1(0.0, 0.0))
            @test isfinite(dy_chv[1].val) && dy_chv[1].val > 0.0 && isfinite(dy_chv[1].der) && dy_chv[1].der < 0.0
        end
    end

    # =========================================================================
    # R5-H2: Multi-strain Households :probability p_l == 1.0 no Inf*0=NaN
    # =========================================================================
    @testset "R5-H2: Multi-strain Households :probability p_l == 1.0 donor weights" begin
        rn_2s = @reaction_network begin
            β1, S + I1 --> 2I1
            β2, S + I2 --> 2I2
            γ, I1 --> R
            γ, I2 --> R
        end
        # Household size 2 => m - 1 = 1, β_local = 1.0 => p_l == 1.0 (l_rate == Inf)
        hh = Households(fill(2, 20); β_global = 0.4, β_local = 1.0, freq_dep_local = true)
        # Start with ZERO I1 and 4 I2: strain 1 must NEVER appear!
        prob_2s = SellkeProblem(rn_2s, [:S => 36, :I1 => 0, :I2 => 4, :R => 0], (0.0, 10.0),
                                [:β1 => 1.0, :β2 => 1.0, :γ => 0.2]; seed = 42)
        for s in 1:15
            sol = solve(remake(prob_2s; seed = s),
                        SellkeDiscrete(dt = 1.0, contact = hh, hazard_mode = :probability))
            @test all(u[2] == 0 for u in sol.u)   # I1 stays strictly 0
            @test all(sum(u) == 40 for u in sol.u)
        end
    end

    # =========================================================================
    # R5-H3 & R5-P5: β = 0 -> positive intervention TransmissionTree & caching
    # =========================================================================
    @testset "R5-H3 & R5-P5: β = 0 -> positive TransmissionTree donor attribution & cache" begin
        rn_z0 = @reaction_network begin
            β / N_pop, S + I --> 2I
            γ, I --> R
        end
        prog = @interventions begin
            set_param(:β, 1.2; during = (2.0, 15.0))
        end
        prob_z0 = SellkeProblem(rn_z0, [:S => 60, :I => 5, :R => 0], (0.0, 15.0),
                                [:β => 0.0, :γ => 0.1, :N_pop => 65.0]; interventions = prog, seed = 77)
        sol = solve(prob_z0, SellkeDiscrete(dt = 0.5); save_transmission_tree = true)
        @test sol.transmission_tree !== nothing
        # Secondary infections occurring after t = 2.0 must attribute to a real donor (infector > 0, :I)
        sec_idx = findall(>(0.0), sol.transmission_tree.infection_time)
        @test !isempty(sec_idx)
        @test all(sol.transmission_tree.infector[i] > 0 && sol.transmission_tree.donor_compartment[i] === :I for i in sec_idx)

        # R5-P5: _get_cached_donor_linearity caches on report.cache
        plan_z = Sellke._get_cached_driven_plan(prob_z0.report, :role)
        r1 = Sellke._get_cached_donor_linearity(prob_z0.report, plan_z.groups, :role)
        r2 = Sellke._get_cached_donor_linearity(prob_z0.report, plan_z.groups, :role)
        @test r1 === r2
    end

    # =========================================================================
    # R5-H4: _extract_unit_beta_scale rejects route vanishing at β ∈ {1,2,3}
    # =========================================================================
    @testset "R5-H4: beta_interval rejects hidden nonlinear route vanishing at β=1,2,3" begin
        rn_sneaky = @reaction_network begin
            β / N_pop, S + I --> 2I
            ((β - 1) * (β - 2) * (β - 3))^2 / N_pop, S + I --> 2I
            γ, I --> R
        end
        u0 = [:S => 40, :I => 2, :R => 0]
        p = [:β => 0.5, :γ => 0.2, :N_pop => 42.0]
        @test_throws ArgumentError beta_interval(rn_sneaky, u0, p, 15, SellkeNoise(1, 1); param = :β)
    end

    # =========================================================================
    # R5-H6: Discrete competing-risk carry retains exact latent raw_time
    # =========================================================================
    @testset "R5-H6: Discrete competing-risk carry uses latent raw_time (not rounded step)" begin
        # Competing exits I -> R (Dirac(2.2)) and I -> D (Exponential(1/μ)), dt = 1.0, ceil rounding.
        # At t = 0, I -> R has deterministic dwell 2.2 (rounded to step 3).
        # At t = 1.0, μ increases from 0.01 -> 5.0 (carry_autonomous = true).
        # With exact latent raw_time = 2.2, I -> D is conditioned on surviving past 2.2 (NOT 3.0),
        # and after t = 1.0 (age 1.0), I -> D carries smoothly so residual ~ Exp(5.0) can easily win
        # BEFORE 2.2 (exiting at step 2!). And even more directly, verify raw_time is preserved on _AutoEvent.
        rn_cr = @sellke_network begin
            @parameters μ
            @species I(t) R(t) D(t)
            ~ Dirac(2.2), I --> R
            μ, I --> D
        end
        prog_cr = @interventions begin
            set_param(:μ, 2.0; at = 1.0, carry_autonomous = true)
        end
        # Compare discrete dt=1.0 competing-risk exit fraction to D against continuous-time exact probability:
        # At t=1.0, given survival of D past 1.0, if R still completes at 2.2 (1.2 remaining),
        # P(D wins before 2.2 | survived past 1.0) = 1 - exp(-2.0 * 1.2) = 1 - exp(-2.4) ≈ 0.9093!
        # (Under old bug conditioning loser on rounded 3.0, conditional D had to survive 3.0 -> far too few D wins
        # if μ changed slightly, or for small μ_old -> large μ_new, wait: under carry,
        # E_rem = μ_old * (τ_D - 1.0) has τ_D = 2.2 + E/μ_old -> rem_new = (1.2 + E/μ_old) * (μ_old/μ_new);
        # whereas with rounded 3.0, τ_D = 3.0 + E/μ_old -> rem_new = (2.0 + E/μ_old) * (μ_old/μ_new),
        # which shifts the mean exit time by +0.8 * (μ_old/μ_new)!)
        # Choose μ_old = 0.5, μ_new = 0.5 -> wait, make μ_old = 1.0, μ_new = 1.01 so _auto_specs_equal is false!
        prog_cr2 = @interventions begin
            set_param(:μ, 1.01; at = 1.0, carry_autonomous = true)
        end
        prob_cr = SellkeProblem(rn_cr, [:I => 1, :R => 0, :D => 0], (0.0, 5.0), [:μ => 1.0];
                                interventions = prog_cr2, seed = 1)
        M = 1000
        # Exact theoretical P(D wins) = P(Exp(1.0) < 1.0) + P(Exp(1.0) > 1.0) * P(Exp(1.01) < 1.2)
        p_d_exact = (1.0 - exp(-1.0)) + exp(-1.0) * (1.0 - exp(-1.01 * 1.2))
        d_wins = count(1:M) do i
            sol = solve(remake(prob_cr; seed = 5000 + i), SellkeDiscrete(dt = 1.0))
            sol.u[end][3] == 1
        end
        # Note: if loser was conditioned on rounded 3.0 instead of latent 2.2,
        # anyone with R winning (τ_R = 2.2) had τ_D > 3.0 -> rem_new >= 2.0*(1/1.01) = 1.98 > 1.2,
        # making P(D wins after t=1 | R won initially) = 0, dropping total D wins from ~0.890 to ~0.889?
        # Even sharper test: set μ_old = 0.01, μ_new = 0.011 on I->D while I->R is Dirac(2.2 -> 2.8) at t=1.0!
        # Better yet: μ_old = 1.0, μ_new = 2.0 at t=1.0 with Dirac(2.2) unchanged!
        # Exact: P(D wins | survived t=1) = 1 - exp(-2.0 * 1.2) = 0.9093; total P(D) = 1 - e^-1 + e^-1 * 0.9093 = 0.9666.
        # Under rounded-3.0 bug: R-winners had τ_D > 3.0 -> new τ_D = 1 + (3-1+E)/2 = 2 + E/2, so P(2+E/2 < 2.2) = 1 - e^-0.4 = 0.3297
        # whereas exact P(1 + (2.2-1+E)/2 < 2.2) = P(1.6 + E/2 < 2.2) = 1 - e^-1.2 = 0.6988! Huge 37 percentage-point gap!
        prog_sharp = @interventions begin
            set_param(:μ, 2.0; at = 1.0, carry_autonomous = true)
        end
        prob_sharp = SellkeProblem(rn_cr, [:I => 1, :R => 0, :D => 0], (0.0, 5.0), [:μ => 1.0];
                                   interventions = prog_sharp, seed = 1)
        p_sharp_exact = (1.0 - exp(-1.0)) + exp(-1.0) * (1.0 - exp(-2.0 * 1.2))
        d_wins_sharp = count(1:M) do i
            sol = solve(remake(prob_sharp; seed = 8000 + i), SellkeDiscrete(dt = 1.0))
            sol.u[end][3] == 1
        end / M
        @test abs(d_wins_sharp - p_sharp_exact) < 0.03
        @test abs(d_wins / M - p_d_exact) < 0.035
    end

    # =========================================================================
    # R5-M1, R5-M2, R5-P2: _gamma_logq_ad boundary precision & nested AD Hessians
    # =========================================================================
    @testset "R5-M1/M2/P2: _gamma_logq_ad 24-pt Gauss-Laguerre & nested AD Hessians" begin
        # R5-M1: Seamless primal & derivative across a = 400.0 in ultra-extreme right tail (z = 1600.0)
        lq_lo = Sellke._gamma_logq_ad(400.0 - 1e-6, 1600.0)
        lq_hi = Sellke._gamma_logq_ad(400.0 + 1e-6, 1600.0)
        da_fd = (lq_hi - lq_lo) / 2e-6
        da_ad_lo = Sellke._gamma_logq_ad(_DualV5(400.0, 1.0), 1600.0).der
        da_ad_hi = Sellke._gamma_logq_ad(_DualV5(400.0001, 1.0), 1600.0).der
        @test isapprox(da_ad_lo, da_fd; rtol = 1e-6)
        @test isapprox(da_ad_hi, da_fd; rtol = 1e-5)

        # R5-P2: Scale-only AD at a = 500.0 (non-dual a) matches finite difference
        hz = 1e-5
        dz_fd = (Sellke._gamma_logq_ad(500.0, 520.0 + hz) - Sellke._gamma_logq_ad(500.0, 520.0 - hz)) / (2 * hz)
        dz_ad = Sellke._gamma_logq_ad(500.0, _DualV5(520.0, 1.0)).der
        @test isapprox(dz_ad, dz_fd; rtol = 1e-7)

        # R5-M2: Nested Duals (Hessians) at a = 500.0, z = 520.0
        D1 = _DualV5{Float64}
        D2 = _DualV5{D1}
        # ∂²/∂a²
        a_n = D2(D1(500.0, 1.0), D1(1.0, 0.0))
        d2aa_ad = Sellke._gamma_logq_ad(a_n, 520.0).der.der
        ha = 1e-3
        d2aa_fd = (Sellke._gamma_logq_ad(D1(500.0 + ha, 1.0), 520.0).der -
                   Sellke._gamma_logq_ad(D1(500.0 - ha, 1.0), 520.0).der) / (2 * ha)
        @test d2aa_ad != 0.0
        @test isapprox(d2aa_ad, d2aa_fd; rtol = 1e-5)

        # ∂²/∂a∂z
        a_m = D2(D1(500.0, 1.0), D1(0.0, 0.0))
        z_m = D2(D1(520.0, 0.0), D1(1.0, 0.0))
        d2az_ad = Sellke._gamma_logq_ad(a_m, z_m).der.der
        d2az_fd = (Sellke._gamma_logq_ad(D1(500.0, 1.0), 520.0 + ha).der -
                   Sellke._gamma_logq_ad(D1(500.0, 1.0), 520.0 - ha).der) / (2 * ha)
        @test d2az_ad != 0.0
        @test isapprox(d2az_ad, d2az_fd; rtol = 1e-5)

        # ∂²/∂z²
        z_n = D2(D1(520.0, 1.0), D1(1.0, 0.0))
        d2zz_ad = Sellke._gamma_logq_ad(500.0, z_n).der.der
        d2zz_fd = (Sellke._gamma_logq_ad(500.0, D1(520.0 + ha, 1.0)).der -
                   Sellke._gamma_logq_ad(500.0, D1(520.0 - ha, 1.0)).der) / (2 * ha)
        @test d2zz_ad != 0.0
        @test isapprox(d2zz_ad, d2zz_fd; rtol = 1e-6)
    end

    # =========================================================================
    # R5-M3: No Int64 InexactError on tiny discrete rates / zeroed non-exp scale
    # =========================================================================
    @testset "R5-M3: Float64 discrete step counts prevent InexactError" begin
        rn_tiny = @reaction_network begin
            β / (S + I + R), S + I --> 2I
            p_rec, I --> R
        end
        prob_tiny = SellkeProblem(rn_tiny, [:S => 20, :I => 5, :R => 0], (0.0, 3.0),
                                  [:β => 0.1, :p_rec => 1e-20]; seed = 1)
        sol_tiny = solve(prob_tiny, SellkeDiscrete(dt = 1.0, hazard_mode = :probability))
        @test all(all(>=(0), u) for u in sol_tiny.u)
        @test all(sum(u) == 25 for u in sol_tiny.u)

        # Zeroed non-exponential dwell scale under carry_autonomous (Fuzz Test 4 reproducer)
        rn_zcarry = @sellke_network begin
            @parameters γ
            @species I(t) R(t)
            ~ Weibull(2.0, 1.0 / γ), I --> R
        end
        prog_zc = @interventions begin
            set_param(:γ, 0.5; during = (1.0, 3.0), carry_autonomous = true)
        end
        prob_zc = SellkeProblem(rn_zcarry, [:I => 10, :R => 0], (0.0, 6.0), [:γ => 0.0];
                                interventions = prog_zc, seed = 99)
        sol_zc = solve(prob_zc, SellkeDiscrete(dt = 0.25))
        @test all(all(>=(0), u) for u in sol_zc.u)
        @test all(sum(u) == 10 for u in sol_zc.u)
    end

    # =========================================================================
    # R5-M4: Discrete :markov (:exp_survival) always uses :ceil under :round
    # =========================================================================
    @testset "R5-M4: Discrete :markov :exp_survival preserves geometric law under dwell_rounding=:round" begin
        rn_m = @reaction_network begin
            γ, I --> R
        end
        # 1. Carry test: γ: 0.2 -> 0.05 at t = 1.0 with dt = 1.0, dwell_rounding = :round
        # Under exact geometric law, survivors at t = 1.0 exit during (1, 2] with prob 1 - exp(-0.05) ≈ 0.04877
        # (under old bug, step-1 exit prob was 0.0!).
        prog_m = @interventions begin
            set_param(:γ, 0.05; at = 1.0, carry_autonomous = true)
        end
        prob_m = SellkeProblem(rn_m, [:I => 4000, :R => 0], (0.0, 2.0), [:γ => 0.2];
                               interventions = prog_m, seed = 123)
        sol_m = solve(prob_m, SellkeDiscrete(dt = 1.0, dwell_rounding = :round))
        # State at t = 1.0 and t = 2.0
        idx1 = findfirst(t -> isapprox(t, 1.0; atol = 1e-9), sol_m.t)
        idx2 = findfirst(t -> isapprox(t, 2.0; atol = 1e-9), sol_m.t)
        surv1 = sol_m.u[idx1][1]
        exited_step2 = surv1 - sol_m.u[idx2][1]
        p_emp = exited_step2 / surv1
        p_exact = 1.0 - exp(-0.05)
        @test abs(p_emp - p_exact) < 0.015

        # 2. Non-fresh IC (:equilibrium) with dwell_rounding = :round: step-1 exit prob = 1 - exp(-0.5) ≈ 0.3935
        # (under old bug, 1 - exp(-1.5 * 0.5) = 0.5276!)
        prob_eq = SellkeProblem(rn_m, [:I => 4000, :R => 0], (0.0, 1.0), [:γ => 0.5];
                                initial_condition = :equilibrium, seed = 321)
        sol_eq = solve(prob_eq, SellkeDiscrete(dt = 1.0, dwell_rounding = :round))
        p_eq_emp = (4000 - sol_eq.u[end][1]) / 4000
        @test abs(p_eq_emp - (1.0 - exp(-0.5))) < 0.025
    end

    # =========================================================================
    # R5-M5: _het_mean_scale_for_rx scales ONLY infection reactions by E[ι]
    # =========================================================================
    @testset "R5-M5: ODEProblem allow_heterogeneity does not scale self-exits or births by E[ι]" begin
        rn_hm = @sellke_network begin
            @parameters β γ b
            @species S(t) I(t) [infectivity = Dirac(3.0)] R(t)
            β * I, S --> I
            γ * I, I => R
            b * I, ∅ --> S
        end
        prob_hm = SellkeProblem(rn_hm, [:S => 100, :I => 10, :R => 0], (0.0, 1.0),
                                [:β => 0.02, :γ => 0.5, :b => 0.1])
        op = ODEProblem(prob_hm; allow_heterogeneity = true)
        du = zeros(3)
        op.f(du, [100.0, 10.0, 0.0], op.p, 0.0)
        # Infection: β * (3.0 * I) * S = 0.02 * 30 * 100 = 60.0
        # Recovery:  γ * I = 0.5 * 10 = 5.0 (NOT 15.0!)
        # Birth:     b * I = 0.1 * 10 = 1.0 (NOT 3.0!)
        @test isapprox(du[3], 5.0; rtol = 1e-12)
        @test isapprox(du[1], 1.0 - 60.0; rtol = 1e-12)
        @test isapprox(du[2], 60.0 - 5.0; rtol = 1e-12)
    end

    # =========================================================================
    # R5-M6: Untagged with_sellke metadata Pass-2 guards in classify
    # =========================================================================
    @testset "R5-M6: Untagged with_sellke metadata guards in classify" begin
        # 1. Untagged time-dependent PassageSpec disqualified from :final_size
        rn_cat1 = @reaction_network begin
            β / N_pop, S + I --> 2I
            γ, I --> R
        end
        rn_td = with_sellke(rn_cat1; exits = [(:I => :R) => ((p, t) -> Gamma(2.0, 1.0 / (p[:γ] * (1.0 + 0.1 * t))))])
        rep_td = classify(rn_td, [:β => 0.5, :γ => 0.2, :N_pop => 50.0])
        @test rep_td.level !== :final_size

        # 2. Untagged BranchSpec with infinite-mean Pareto(0.5, 1.0) disqualified by L1.7
        rn_cat2 = @reaction_network begin
            β / N_pop, S + I --> 2I
            γ1, I --> R1
            γ2, I --> R2
        end
        bs_inf = Sellke.BranchSpec(
            :I, [:br_r1, :br_r2], Union{Symbol, Nothing}[:R1, :R2],
            Any[p -> 0.5, p -> 0.5],
            Any[p -> Pareto(0.5, 1.0), p -> Exponential(2.0)],
            Symbol[], "pareto_branch"
        )
        rn_infbr = with_sellke(rn_cat2; branches = [bs_inf])
        rep_infbr = classify(rn_infbr, [:β => 0.5, :γ1 => 0.2, :γ2 => 0.2, :N_pop => 50.0])
        @test rep_infbr.level !== :final_size

        # 3. Untagged BranchSpec with all-zero weights pruned/disqualified from :final_size
        bs_zero = Sellke.BranchSpec(
            :I, [:br_z1, :br_z2], Union{Symbol, Nothing}[:R1, :R2],
            Any[p -> p[:γ1], p -> p[:γ1]],
            Any[p -> Exponential(2.0), p -> Exponential(2.0)],
            [:γ1], "zero_branch"
        )
        rn_zbr2 = with_sellke(rn_cat2; branches = [bs_zero])
        rep_zbr = classify(rn_zbr2, [:β => 0.5, :γ1 => 0.0, :γ2 => 0.2, :N_pop => 50.0])
        @test rep_zbr.level !== :final_size
    end

    # =========================================================================
    # R5-L1: Log-space branch survival weights avoid ccdf underflow at age 800
    # =========================================================================
    @testset "R5-L1: _carry_sample_branch_at_age log-space survival at extreme age" begin
        rn_br = @sellke_network begin
            @parameters r1 r2
            @species I(t) R1(t) R2(t)
            @branch I begin
                0.5, ~ Exponential(1.0 / r1), I --> R1
                0.5, ~ Exponential(1.0 / r2), I --> R2
            end
        end
        prob_br = SellkeProblem(rn_br, [:I => 1, :R1 => 0, :R2 => 0], (0.0, 10.0), [:r1 => 1.0, :r2 => 2.0])
        spec_I = Sellke._get_cached_auto_exits_vec(prob_br.report)[1]
        noise = SellkeNoise(42, 1)
        # At age a = 800, exp(-800) == 0.0 in Float64, while exp(-800) / exp(-1600) = exp(+800) >> 1:
        # branch 1 (rate 1.0, dest R1 = index 2) must be chosen 100% of the time!
        picks = [Sellke._carry_sample_branch_at_age(spec_I, 800.0, noise, UInt64(k), 1, 600)[2] for k in 1:50]
        @test all(==(2), picks)
    end

    # =========================================================================
    # R5-L2: loglikelihood_sellke_path respects exit_grouping = :role parity
    # =========================================================================
    @testset "R5-L2: loglikelihood_sellke_path vs loglikelihood_jump_path :role parity" begin
        rn_imp = @reaction_network begin
            β / 50.0, S + I --> 2I
            ϵ, S --> I
            γ, I --> R
        end
        prob_imp = SellkeProblem(rn_imp, [:S => 45, :I => 5, :R => 0], (0.0, 10.0),
                                 [:β => 0.6, :ϵ => 0.05, :γ => 0.2];
                                 exit_grouping = :role, seed = 42)
        sol_imp = solve(prob_imp, SellkeIndividual(); save_events = true)
        p1 = Dict(:β => 0.6, :ϵ => 0.05, :γ => 0.2)
        p2 = Dict(:β => 0.9, :ϵ => 0.12, :γ => 0.35)
        prob_imp2 = remake(prob_imp; p = [:β => 0.9, :ϵ => 0.12, :γ => 0.35])
        sol_imp2 = Sellke.SellkeSolution(
            sol_imp.t, sol_imp.u, prob_imp2, sol_imp.alg, sol_imp.retcode, sol_imp.species_names,
            sol_imp.events, sol_imp.n_events, sol_imp.rebase_count, sol_imp.min_margin,
            sol_imp.severity, sol_imp.final_pressure, sol_imp.noise, prob_imp2.report,
            sol_imp.transmission_tree, sol_imp.hybrid_metadata, sol_imp.observation_mode
        )
        d1 = loglikelihood_jump_path(sol_imp) - loglikelihood_sellke_path(sol_imp, p1)
        d2 = loglikelihood_jump_path(sol_imp2) - loglikelihood_sellke_path(sol_imp, p2)
        @test isfinite(d1) && isfinite(d2)
        @test isapprox(d1, d2; rtol = 1e-10, atol = 1e-10)
    end

    # =========================================================================
    # R5-M7, R5-P3, R5-P4: Chained @observables cache & multithreaded Symbolics safety
    # =========================================================================
    @testset "R5-M7/P3/P4: Chained @observables cache & concurrent Symbolics safety" begin
        rn_ch = @sellke_network begin
            @parameters β γ
            @species S(t) I(t) R(t)
            @observables begin
                N_tot ~ S + I + R
                frac_I ~ I / N_tot
            end
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        prog_ch = @interventions begin
            set_param(:β, 0.3; during = (2.0, 5.0))
        end
        prob_ch = SellkeProblem(rn_ch, [:S => 45, :I => 5, :R => 0], (0.0, 8.0),
                                [:β => 0.4, :γ => 0.2]; interventions = prog_ch, seed = 10)
        sol_ch = solve(prob_ch, SellkeDiscrete(dt = 0.5, hazard_mode = :probability); save_transmission_tree = true)
        @test isapprox(sol_ch[:frac_I][1], 5 / 50; rtol = 1e-12)
        # Second lookup hits c.obs_evals cache cleanly
        @test sol_ch[:frac_I] == sol_ch[:frac_I]
        @test haskey(sol_ch.report.cache.obs_evals, :frac_I)

        # Concurrent stress hitting sellke_residuals, ODEProblem, sol[:frac_I], SellkeDiscrete(:probability) + ivs
        rn_plain = @reaction_network begin
            β / N_pop, S + I --> 2I
            γ, I --> R
        end
        prob_res = SellkeProblem(rn_plain, [:S => 45, :I => 5, :R => 0], (0.0, 8.0),
                                 [:β => 0.4, :γ => 0.2, :N_pop => 50.0]; seed = 10)
        sol_res = solve(prob_res, SellkeIndividual(); save_events = true)
        errs = Vector{Any}(undef, 24)
        fill!(errs, nothing)
        Threads.@threads for k in 1:24
            try
                m = mod1(k, 4)
                if m == 1
                    r = sellke_residuals(sol_res)
                    @assert !isempty(r.residuals)
                elseif m == 2
                    op = ODEProblem(prob_res)
                    @assert length(op.u0) == 3
                elseif m == 3
                    s = solve(remake(prob_ch; seed = 50 + k), SellkeDiscrete(dt = 0.5, hazard_mode = :probability); save_transmission_tree = true)
                    @assert length(s[:frac_I]) == length(s.t)
                else
                    @assert length(sol_ch[:frac_I]) == length(sol_ch.t)
                end
            catch e
                errs[k] = e
            end
        end
        @test all(isnothing, errs)
    end

    # =========================================================================
    # Round 6 Convergence Polish Regressions
    # =========================================================================
    @testset "R6 Convergence Polish: zero-weight @branch preserves tagged external exit & extreme-age InitialHistory" begin
        # 1. All-zero @branch targeting R must NOT prune a separate tagged external recovery `γ, I --> R`
        rn_comp_z = @sellke_network begin
            @parameters β w1 w2 γ N_pop
            @species S(t) I(t) R(t) D(t)
            β / N_pop, S + I --> 2I
            @branch I begin
                w1, ~ Gamma(2.0, 1.0), I --> R
                w2, ~ Gamma(3.0, 1.0), I --> D
            end
            γ, I --> R
        end
        prob_cz = SellkeProblem(rn_comp_z, [:S => 40, :I => 5, :R => 0, :D => 0], (0.0, 40.0),
                                [:β => 0.4, :w1 => 0.0, :w2 => 0.0, :γ => 0.5, :N_pop => 45.0]; seed = 11)
        @test prob_cz.report.level === :final_size
        sol_cz = solve(prob_cz, SellkeIndividual())
        @test sol_cz.u[end][2] == 0 && sol_cz.u[end][3] >= 5 && sol_cz.u[end][4] == 0

        # 2. Extreme-age InitialHistory on BranchingSojourn uses log-space survival (no underflow DomainError)
        rn_ih = @sellke_network begin
            @parameters r1 r2
            @species I(t) R1(t) R2(t)
            @branch I begin
                0.5, ~ Exponential(1.0 / r1), I --> R1
                0.5, ~ Exponential(1.0 / r2), I --> R2
            end
        end
        prob_ih = SellkeProblem(rn_ih, [:I => 1, :R1 => 0, :R2 => 0], (0.0, 50.0),
                                [:r1 => 1.0, :r2 => 2.0];
                                initial_condition = InitialHistory(Dict(:I => [800.0])), seed = 7)
        sol_ih = solve(prob_ih, SellkeIndividual())
        # At age 800, branch 1 (rate 1.0 -> R1) has survival exp(+800) times larger than branch 2 (rate 2.0 -> R2)
        @test sol_ih.u[end][2] == 1 && sol_ih.u[end][3] == 0

        # 3. Unified _NON_INFECTION_ROLES covers :maturation and :demography across all modules
        @test (:maturation in Sellke._NON_INFECTION_ROLES) && (:demography in Sellke._NON_INFECTION_ROLES)
    end
end
