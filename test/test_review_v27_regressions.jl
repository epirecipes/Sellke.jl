using Test
using Sellke
using Distributions
using Catalyst
using Graphs
using JumpProcesses
using SciMLBase
using SpecialFunctions
using Random

# Local minimal Dual matching ForwardDiff 1.5.0 semantics (field :der inspected by _dual_abs_le)
struct _R27Dual <: Real
    v::Float64
    der::Float64
end
_R27Dual(x::Real) = _R27Dual(Float64(x), 0.0)
_R27Dual(x::_R27Dual) = x
Base.float(x::_R27Dual) = x
Base.Float64(x::_R27Dual) = x.v
Base.promote_rule(::Type{_R27Dual}, ::Type{T}) where {T <: Real} = _R27Dual
Base.convert(::Type{_R27Dual}, x::_R27Dual) = x
Base.convert(::Type{_R27Dual}, x::Real) = _R27Dual(Float64(x), 0.0)
Base.zero(::Type{_R27Dual}) = _R27Dual(0.0, 0.0)
Base.one(::Type{_R27Dual}) = _R27Dual(1.0, 0.0)
Base.iszero(x::_R27Dual) = iszero(x.v) && iszero(x.der)
Base.isfinite(x::_R27Dual) = isfinite(x.v)
Base.isinf(x::_R27Dual) = isinf(x.v)
Base.isnan(x::_R27Dual) = isnan(x.v)
Base.isinteger(x::_R27Dual) = isinteger(x.v)
Base.:(==)(a::_R27Dual, b::_R27Dual) = a.v == b.v && a.der == b.der
Base.:(==)(a::_R27Dual, b::Real) = a.v == b && iszero(a.der)
Base.:(==)(a::Real, b::_R27Dual) = a == b.v && iszero(b.der)
Base.:(<)(a::_R27Dual, b::_R27Dual) = a.v < b.v || (a.v == b.v && a.der < b.der)
Base.:(<)(a::_R27Dual, b::Real) = a < _R27Dual(b)
Base.:(<)(a::Real, b::_R27Dual) = _R27Dual(a) < b
Base.:(<=)(a::_R27Dual, b::_R27Dual) = a < b || a == b
Base.:(<=)(a::_R27Dual, b::Real) = a <= _R27Dual(b)
Base.:(<=)(a::Real, b::_R27Dual) = _R27Dual(a) <= b
Base.abs(a::_R27Dual) = a.v < 0.0 ? _R27Dual(-a.v, -a.der) : _R27Dual(a.v, a.der)
Base.:(+)(a::_R27Dual, b::_R27Dual) = _R27Dual(a.v + b.v, a.der + b.der)
Base.:(-)(a::_R27Dual) = _R27Dual(-a.v, -a.der)
Base.:(-)(a::_R27Dual, b::_R27Dual) = _R27Dual(a.v - b.v, a.der - b.der)
Base.:(*)(a::_R27Dual, b::_R27Dual) = _R27Dual(a.v * b.v, a.v * b.der + a.der * b.v)
Base.:(/)(a::_R27Dual, b::_R27Dual) = _R27Dual(a.v / b.v, (a.der * b.v - a.v * b.der) / (b.v * b.v))
Base.inv(a::_R27Dual) = _R27Dual(inv(a.v), -a.der / (a.v * a.v))
Base.sqrt(a::_R27Dual) = _R27Dual(sqrt(a.v), a.der / (2.0 * sqrt(a.v)))
Base.exp(a::_R27Dual) = (e = exp(a.v); _R27Dual(e, e * a.der))
Base.expm1(a::_R27Dual) = _R27Dual(expm1(a.v), exp(a.v) * a.der)
Base.log(a::_R27Dual) = _R27Dual(log(a.v), a.der / a.v)
Base.log1p(a::_R27Dual) = _R27Dual(log1p(a.v), a.der / (1.0 + a.v))
Base.:(^)(a::_R27Dual, b::_R27Dual) = exp(b * log(a))
Base.:(^)(a::_R27Dual, n::Integer) = _R27Dual(a.v^n, n * a.v^(n - 1) * a.der)
Base.ldexp(a::_R27Dual, e::Integer) = _R27Dual(ldexp(a.v, e), ldexp(a.der, e))
SpecialFunctions.loggamma(x::_R27Dual) = _R27Dual(SpecialFunctions.loggamma(x.v), SpecialFunctions.digamma(x.v) * x.der)
SpecialFunctions.digamma(x::_R27Dual) = _R27Dual(SpecialFunctions.digamma(x.v), SpecialFunctions.trigamma(x.v) * x.der)
Sellke._primal_f64(x::_R27Dual) = x.v

@testset "Round 27 Regression Fixes" begin

    @testset "R27-H1: h_exp_buf respected across Individual, OrderStat, Hybrid, Discrete reaction/outcome/donor selection" begin
        # Same-outcome reactions: 1e320 vs 1e200 => reaction 1 must always win across all 4 solvers
        r1 = @reaction_network begin
            b, S + I --> 2I
            a, S + I --> 2I
            1.0, I --> R
        end
        q1 = SellkeProblem(with_sellke(r1; species = [:I => SpeciesSellkeSpec(infectivity = Dirac(1e200))]),
                           [:S => 1, :I => 1, :R => 0], (0.0, 1e-10), [:b => 1e120, :a => 1.0];
                           exit_grouping = :combined)
        for alg in (SellkeOrderStat(), SellkeHybrid(CalendarTimeInversion()), SellkeIndividual(), SellkeDiscrete(dt = 1e-11))
            sol = solve(q1, alg; save_events = true)
            @test sol.events.reaction_ids == [1]
        end

        # Counter-distinct outcomes: 1e320 (no C) vs 1e200 (+ C) => reaction 1, C == 0
        r2 = @reaction_network begin
            b, S + I --> 2I
            a, S + I --> 2I + C
            1.0, I --> R
        end
        q2 = SellkeProblem(with_sellke(r2; species = [:I => SpeciesSellkeSpec(infectivity = Dirac(1e200))]),
                           [:S => 1, :I => 1, :R => 0, :C => 0], (0.0, 1e-10), [:b => 1e120, :a => 1.0];
                           exit_grouping = :combined, counter_species = [:C])
        for alg in (SellkeOrderStat(), SellkeHybrid(CalendarTimeInversion()), SellkeIndividual(), SellkeDiscrete(dt = 1e-11))
            sol = solve(q2, alg; save_events = true)
            @test sol.events.reaction_ids == [1]
            @test sol.u[end][4] == 0
        end

        # Non-Level-1 SIRS underflow & overflow outcome selection in SellkeIndividual + SellkeDiscrete
        r_sirs = @reaction_network begin
            b1, S + I1 --> I1 + E1
            b2, S + I2 --> I2 + E2
            1.0, E1 --> R
            1.0, E2 --> R
            0.1, R --> S
        end
        q_ov = SellkeProblem(with_sellke(r_sirs; species = [:I1 => SpeciesSellkeSpec(infectivity = Dirac(1e300)),
                                                            :I2 => SpeciesSellkeSpec(infectivity = Dirac(1.0))]),
                             [:S => 10, :I1 => 1, :I2 => 1, :E1 => 0, :E2 => 0, :R => 0],
                             (0.0, 1e-10), [:b1 => 1e50, :b2 => 100.0])
        for alg in (SellkeIndividual(), SellkeDiscrete(dt = 1e-11))
            sol = solve(q_ov, alg; save_events = true)
            @test sol[:E1][end] == 10 && sol[:E2][end] == 0
        end

        # Underflow vs finite in SIRS: 1e-350 vs 1e-3 => I1 (finite 1e-3) must win, never I2 (1e-350)
        q_uf = SellkeProblem(with_sellke(r_sirs; species = [:I1 => SpeciesSellkeSpec(infectivity = Dirac(1.0)),
                                                            :I2 => SpeciesSellkeSpec(infectivity = Dirac(1e-150))]),
                             [:S => 20, :I1 => 1, :I2 => 1, :E1 => 0, :E2 => 0, :R => 0],
                             (0.0, 2000.0), [:b1 => 1e-3, :b2 => 1e-200])
        sol_uf = solve(q_uf, SellkeIndividual(); noise = SellkeNoise(1, 1))
        @test sol_uf[:E2][end] == 0

        # save_transmission_tree = true donor-rx selection under use_l1_B with overflowing hazard (Inf/Inf = NaN regression)
        r_tree = @reaction_network begin
            b1, S + I1 --> I1 + I
            b2, S + I2 --> I2 + I
            1.0, I --> R
        end
        q_tree = SellkeProblem(with_sellke(r_tree; species = [:I1 => SpeciesSellkeSpec(infectivity = Dirac(1e300)),
                                                              :I2 => SpeciesSellkeSpec(infectivity = Dirac(1.0))]),
                               [:S => 10, :I1 => 1, :I2 => 1, :I => 0, :R => 0],
                               (0.0, 1e-10), [:b1 => 1e50, :b2 => 100.0])
        sol_tr = solve(q_tree, SellkeIndividual(); save_transmission_tree = true, save_events = true)
        @test count(==(1), sol_tr.events.reaction_ids) == 10
        @test count(==(2), sol_tr.events.reaction_ids) == 0
    end

    @testset "R27-H2: Disjoint sub_id=3 prevents R26-H5 nested reaction-selection collision" begin
        r = @reaction_network begin
            b, S + I --> 2I + C
            a, S + I --> 2I + C
            2.0, S + I --> 2I
            1.0, I --> R
        end
        q = SellkeProblem(r, [:S => 100, :I => 10, :R => 0, :C => 0],
                          (0.0, 10.0), [:b => 1.0, :a => 1.0]; counter_species = [:C])
        sol = solve(q, SellkeIndividual(); save_events = true, noise = SellkeNoise(1, 1))
        c1 = count(==(1), sol.events.reaction_ids)
        c2 = count(==(2), sol.events.reaction_ids)
        c3 = count(==(3), sol.events.reaction_ids)
        @test c1 > 10 && c2 > 10 && c3 > 20
        @test c1 + c2 + c3 == 100
        # GaussianSellkeNoise layout reserves 4 disjoint branch sub_ids
        dims = gaussian_noise_dim(q)
        gn = GaussianSellkeNoise(zeros(dims.total_dim), dims)
        eid1 = pack_entity_id(1, 1)
        coords = [Sellke._gaussian_coord(gn, LANE_BRANCH, eid1, sid, 1) for sid in 0:3]
        @test all(>(0), coords) && allunique(coords)
    end

    @testset "R27-H3 & R27-M1: SellkeHybrid Λ_val/Λ_exp sync on snap and total_Λ preserved across rebase" begin
        # R27-H3: Multi-group model with overflowing group 1 + underflowing group 2 (trajectory-eligible)
        r_g = @sellke_network begin
            b1, S1 + I1 --> I1 + R
            b2, S1 + I2 --> I2 + R
            b3, S2 + I3 --> I3 + R
            (~ Dirac(0.05)), I1 --> R
            1.0, I2 --> R
            1.0, I3 --> R
        end
        q_g = SellkeProblem(with_sellke(r_g; species = [:I1 => SpeciesSellkeSpec(infectivity = Dirac(1e300)),
                                                        :I3 => SpeciesSellkeSpec(infectivity = Dirac(1e-200))]),
                            [:S1 => 3, :S2 => 1, :I1 => 1, :I2 => 1, :I3 => 1, :R => 0],
                            (0.0, 5.0), [:b1 => 1e50, :b2 => 1.0, :b3 => 1e-200])
        sol_h = solve(q_g, SellkeHybrid(CalendarTimeInversion()); noise = SellkeNoise(1, 1))
        sol_i = solve(q_g, SellkeIndividual(); noise = SellkeNoise(1, 1))
        @test sol_h.u[end] == sol_i.u[end]

        # R27-M1: Overflow rebase preserves final_pressure = Inf (matching SellkeIndividual)
        r_ov = @sellke_network begin
            β, S + I --> 2I
            (~ Dirac(1.0)), I --> R
        end
        q_ov = SellkeProblem(with_sellke(r_ov; species = [:S => SpeciesSellkeSpec(susceptibility = Dirac(1e-320)),
                                                          :I => SpeciesSellkeSpec(infectivity = Dirac(1e200))]),
                             [:S => 1, :I => 1, :R => 0], (0.0, 2.0), [:β => 1e200])
        sh = solve(q_ov, SellkeHybrid(CalendarTimeInversion()); noise = SellkeNoise(1, 1))
        si = solve(q_ov, SellkeIndividual(); noise = SellkeNoise(1, 1))
        @test sh.u[end] == si.u[end]
        @test isinf(sh.final_pressure[:S])
        @test sh.rebase_count >= 1
    end

    @testset "R27-H4: _solve_laplace_fixed_point does not overshoot verified h_fin_cap into +Inf" begin
        m = MultiHitThreshold(Uniform(1.004, 1.006))
        res = Sellke._solve_laplace_fixed_point(m, 1e308, 10.0, 1e-308)
        @test res.total_hazard ≈ 1.0 atol = 1e-12
        @test res.final_size == 0.0
        @test res.susceptible_final == 10.0
        res2 = laplace_final_size_by_scale(m, 1e308; s0 = 1.0, i0 = 1e-308)
        @test res2.total_hazard ≈ 1.0 atol = 1e-12
        @test res2.final_size == 0.0
    end

    @testset "R27-H5: ctmc_sensitivity stiff BigFloat block rebuild & uniformization guard" begin
        # Case 1: Large t*Q scaling (Codex A-M6)
        Q1 = 1e110 * [-1.0 1.0; 2.0 -2.0]
        o1 = ExactCTMCOracle([[0], [1]], Dict([0] => 1, [1] => 2), Q1,
                             Dict(:a => 1e110 * [-1.0 1.0; 0.0 0.0]), 1, [:X])
        s1 = ctmc_sensitivity(o1, 1e200, :a)
        @test s1.pmf ≈ [2/3, 1/3] atol = 1e-12
        @test s1.dpmf ≈ [-2/9, 2/9] atol = 1e-12

        # Case 2: Float64 diagonal rounding drift (Gemini B-H5 / Claude C-L7)
        Q2 = [-1e20 - 1.0  1e20  1.0;
               1e20       -1e20  0.0;
               0.0         0.0   0.0]
        dQ2 = [-1.0  0.0  1.0;
                0.0  0.0  0.0;
                0.0  0.0  0.0]
        o2 = ExactCTMCOracle([[1,0,0], [0,1,0], [0,0,1]],
                             Dict([1,0,0] => 1, [0,1,0] => 2, [0,0,1] => 3),
                             Q2, Dict(:γ => dQ2), 1, [:I, :J, :R])
        s2 = ctmc_sensitivity(o2, 1.0, :γ)
        e_half = exp(-0.5)
        @test s2.pmf ≈ [0.5 * e_half, 0.5 * e_half, 1.0 - e_half] atol = 1e-10
        @test s2.dpmf ≈ [-0.25 * e_half, -0.25 * e_half, 0.5 * e_half] atol = 1e-10

        # Uniformization huge qt throws clean ArgumentError instead of InexactError
        @test_throws ArgumentError ctmc_transient(o2, 1.0; method = :uniformization)
    end

    @testset "R27-H6 & R27-L11: MultiHitThreshold zero-boundary Dual derivatives & no Inf*0 NaN" begin
        h0 = _R27Dual(0.0, 1.0)
        @test survival_laplace(MultiHitThreshold(Gamma(1.0, 2.0)), h0).der ≈ -0.5 atol = 1e-12
        @test effective_hazard(MultiHitThreshold(Gamma(2.0, 2.5)), h0).der ≈ 1.0 / 2.5^2 atol = 1e-12
        @test remaining_susceptibility_var(MultiHitThreshold(Gamma(2.0, 2.5)), h0).der ≈ 2.0 / 2.5^3 atol = 1e-12
        @test remaining_susceptibility_var(MultiHitThreshold(Gamma(3.0, 2.5)), h0).der ≈ -1.0 / 2.5^3 atol = 1e-12
        # Erlang shares implementation
        @test effective_hazard(MultiHitThreshold(Erlang(2, 2.5)), h0).der ≈ 1.0 / 2.5^2 atol = 1e-12
        @test remaining_susceptibility_var(MultiHitThreshold(Erlang(3, 2.5)), h0).der ≈ -1.0 / 2.5^3 atol = 1e-12

        # R27-L11: No Inf * 0 = NaN at H = 0 for tiny θ (Float64 and Dual)
        @test effective_hazard(MultiHitThreshold(Weibull(2.0, 1e-200)), 0.0) == 0.0
        @test remaining_susceptibility_var(MultiHitThreshold(Weibull(3.0, 1e-120)), 0.0) == 0.0
        @test !isnan(effective_hazard(MultiHitThreshold(Weibull(2.0, 1e-200)), h0).v)
        @test effective_hazard(MultiHitThreshold(Weibull(2.0, 1e-200)), h0).v == 0.0
        @test remaining_susceptibility_var(MultiHitThreshold(Weibull(3.0, 1e-120)), h0).v == 0.0
        @test effective_hazard(MultiHitThreshold(Gamma(2.0, 1e-200)), 0.0) == 0.0
        @test remaining_susceptibility_var(MultiHitThreshold(Gamma(3.0, 1e-120)), 0.0) == 0.0
    end

    @testset "R27-H7 & R27-L8: CallableWaning narrow ramp & ExponentialWaning subnormal precision" begin
        w_ramp = CallableWaning(a -> clamp(100.0 * (a - 0.24), 0.0, 1.0))
        s_coarse = simulate_waning(0, 1, 2000.0, Dirac(1.0), w_ramp, (0.0, 0.25); R0_init = 1, dt_max = 0.25)
        s_fine   = simulate_waning(0, 1, 2000.0, Dirac(1.0), w_ramp, (0.0, 0.25); R0_init = 1, dt_max = 0.01)
        @test s_coarse.total_reinfections == 1
        @test s_fine.total_reinfections == 1
        @test s_coarse.t[2] ≈ s_fine.t[2] atol = 1e-10

        # R27-L8: Subnormal ω * a
        w_sub = ExponentialWaning(nextfloat(0.0); max_sus = 2.0^1023)
        ref_sub = Float64(big(2)^1023 * (-expm1(-big(nextfloat(0.0)) * big(0.75))))
        @test w_sub(0.75) ≈ ref_sub rtol = 1e-14
    end

    @testset "R27-H8, R27-M7, R27-D1: Volterra endpoint atoms & competing-clock telescoping" begin
        # R27-H8: Endpoint atomic influx evaluated at age 0 upon entry
        r_seir_dirac = @sellke_network begin
            1.0, S + I --> E + I
            (~ Dirac(1.0)), E --> I
            (~ Dirac(0.25)), I --> R
        end
        q_sd = SellkeProblem(r_seir_dirac, [:S => 1, :E => 10, :I => 0, :R => 0], (0.0, 1.0), [])
        flln_sd = to_volterra_flln(q_sd; dt = 1.0)
        @test flln_sd[:I] ≈ [0.0, 10.0] atol = 1e-12
        @test flln_sd[:S] ≈ [1.0, 1.0] atol = 1e-12
        @test flln_sd[:R] ≈ [0.0, 0.0] atol = 1e-12
        fclt_sd = to_volterra_fclt(q_sd; dt = 1.0, n_paths = 16, seed = 1)
        @test fclt_sd[:I].mean ≈ [0.0, 10.0] atol = 1e-12
        @test fclt_sd[:I].sd ≈ [0.0, 0.0] atol = 1e-12

        # R27-M7: Competing-clock tiny-mass telescoping (no 1-ULP double counting)
        r_comp = @reaction_network begin
            1.0, S + I --> 2I
            γ, I --> R
            γ, I --> D
        end
        q_comp = SellkeProblem(r_comp, [:S => 0, :I => 10^15, :R => 0, :D => 0], (0.0, 10.0), [:γ => 2e-17])
        ref_R = Float64(big(10)^15 * (-expm1(-big(4e-17) * 10)) / 2)
        @test to_volterra_flln(q_comp; dt = 1.0)[:R][end] ≈ ref_R rtol = 1e-12
    end

    @testset "R27-M2: Negative @branch weights rejected instead of silently zero-pruned" begin
        r_br = @sellke_network begin
            β, S + I --> 2I
            @branch I begin
                w1, ~ Gamma(2.0, 1.0), I --> R1
                w2, ~ Gamma(2.0, 1.0), I --> R2
            end
        end
        q_neg = SellkeProblem(r_br, [:S => 5, :I => 2, :R1 => 0, :R2 => 0],
                              (0.0, 5.0), [:β => 0.1, :w1 => -1.0, :w2 => -1.0])
        @test_throws ArgumentError solve(q_neg, SellkeIndividual())
    end

    @testset "R27-M3 & R27-L10: LogNormal(μ, 0) deterministic parity across carry, snap, Ball, CDF" begin
        @test carry_conditional_residual(LogNormal(0.0, 0.0), LogNormal(-1.0, 0.0), 0.7, 1.0) == 0.7
        @test carry_conditional_residual(Exponential(10.0), LogNormal(0.0, 0.0), 2.0, 7.0) == 2.0
        c3 = carry_conditional_residual(LogNormal(0.0, 0.0), Gamma(2.0, 1.0), 0.5, 1.0 + eps())
        @test isfinite(c3) && c3 > 0.5
        # Ball exact final size works for n > 25 with LogNormal(0, 0) matching Dirac(1)
        @test ball_final_size_exact(30, 1, 1.5, 31, LogNormal(0.0, 0.0)) ≈
              ball_final_size_exact(30, 1, 1.5, 31, Dirac(1.0)) atol = 1e-12
        # R27-L10: Consistent Float64 vs Dual inclusive CDF below exp(2)
        d_ln0 = LogNormal(2.0, 0.0)
        x_below = prevfloat(exp(2.0))
        @test Sellke._logcdf_inclusive_ad(d_ln0, x_below) == -Inf
        @test Sellke._logcdf_inclusive_ad(d_ln0, _R27Dual(x_below, 1.0)).v == -Inf
        @test Sellke._logpdf_ad(censored(d_ln0, x_below, Inf), x_below, 0.0) == -Inf
    end

    @testset "R27-M4 & R27-M5: ContinuousFlow zero-multiplier Dual tangents & Exponential override jump_affect!" begin
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        p = SellkeProblem(rn, [:S => 3, :I => 2, :R => 0], (0.0, 1.0), [:β => 1.0, :γ => 1.0])
        cf0 = ContinuousFlow([0.0], (dx, x, u, t) -> fill!(dx, 0.0);
                             hazard_multiplier = (x, u, g, t) -> x[1])
        ode_p = to_ode_problem(p; continuous_flow = cf0)
        u_d = _R27Dual[3.0, 2.0, 0.0, _R27Dual(0.0, 1.0)]
        du_d = similar(u_d)
        ode_p.f(du_d, u_d, ode_p.p, 0.0)
        @test du_d[1].der ≈ -6.0 atol = 1e-12
        jp0 = to_jump_problem(p; continuous_flow = cf0)
        @test jp0.variable_jumps[1].rate(u_d, nothing, 0.0).der ≈ 6.0 atol = 1e-12

        # R27-M5: Exponential exit override + ContinuousFlow(jump_affect!) converts cleanly if JumpProcesses loaded
        q_exp = SellkeProblem(with_sellke(rn; exits = [(:I => :R) => Exponential(2.0)]),
                              [:S => 3, :I => 2, :R => 0], (0.0, 1.0), [:β => 1.0, :γ => 1.0])
        cf_ja = ContinuousFlow([0.0], (dx, x, u, t) -> fill!(dx, 0.0);
                               jump_affect! = (x, u, r, t) -> (x[1] += r))
        ct = convertible_types(q_exp; continuous_flow = cf_ja)
        @test ct[:JumpProblem].status === :exact
        @test ct[:PDMPProblem].status === :exact
        low_e = Sellke._lower_to_markov_system(q_exp; expand_erlang = false, approximate = :none,
                                               max_stages = 50, for_fluid = false)
        @test isempty(low_e.stage_map) && all(>(0), low_e.orig_rx_idxs)
        jp_exp = to_jump_problem(q_exp; continuous_flow = cf_ja)
        @test jp_exp !== nothing
    end

    @testset "R27-M6: Empty _FenwickPool resets internal tree array" begin
        fp = Sellke._FenwickPool()
        for (i, x) in enumerate([1e16, 1.0, 1e16])
            Sellke._fenwick_insert!(fp, i, x)
        end
        for i in 1:3
            Sellke._fenwick_remove!(fp, i)
        end
        @test all(==(0.0), fp.tree)
        for i in 4:6
            Sellke._fenwick_insert!(fp, i, 1.0)
        end
        @test [Sellke._fenwick_sample(fp, u) for u in (0.2, 0.5, 0.8)] == [6, 5, 4]
    end

    @testset "R27-M8: Metropolis acceptance accepts +Inf finite likelihood improvements" begin
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        p = SellkeProblem(rn, [:S => 3, :I => 2, :R => 0], (0.0, 1.0), [:β => 1.0, :γ => 1.0])
        v(s) = first(Sellke._prob_pvec(s.prob))
        for sampler in (discrete_episode_mcmc, ncp_elliptical_slice)
            r_ref = sampler(p, [:β => Exponential(1.0)], s -> v(s) == 1.0 ? -1e100 : 1e100;
                            init_params = [1.0], n_samples = 4, burnin = 0, seed = 7)
            r_big = sampler(p, [:β => Exponential(1.0)], s -> v(s) == 1.0 ? -1e308 : 1e308;
                            init_params = [1.0], n_samples = 4, burnin = 0, seed = 7)
            @test r_big.samples == r_ref.samples
            @test any(!=(1.0), r_big.samples[:, 1])
        end
    end

    @testset "R27-M9, R27-M10, R27-M11: Gamma tails, Weibull near-scale, Competing Pareto" begin
        # R27-M9: Gamma(1,2) hazard at 1e20, Gamma(2, 1e-200) var at 1.0, Gamma(1, 1e±200)
        @test effective_hazard(MultiHitThreshold(Gamma(1.0, 2.0)), 1e20) ≈ 0.5 atol = 1e-15
        @test remaining_susceptibility_var(MultiHitThreshold(Gamma(2.0, 1e-200)), 1.0) ≈ -1.0 atol = 1e-12
        @test effective_hazard(MultiHitThreshold(Gamma(1.0, 1e200)), 1e-200) ≈ 1e-200 rtol = 1e-14
        @test effective_hazard(MultiHitThreshold(Gamma(1.0, 1e-200)), 1e200) ≈ 1e200 rtol = 1e-14

        # R27-M10: Weibull near-scale survival, hazard, var
        a_w = 1e100; b_w = nextfloat(a_w); k_w = 1e16
        w_m = MultiHitThreshold(Weibull(k_w, a_w))
        y_ref = (big(b_w) / big(a_w))^big(k_w)
        @test survival_laplace(w_m, b_w) ≈ Float64(exp(-y_ref)) rtol = 1e-12
        @test effective_hazard(w_m, b_w) ≈ Float64(big(k_w) * y_ref / big(b_w)) rtol = 1e-12
        @test remaining_susceptibility_var(w_m, b_w) ≈ Float64(-big(k_w) * (big(k_w) - 1) * y_ref / big(b_w)^2) rtol = 1e-12

        # R27-M11: Competing Pareto nearby scales
        sr_p = surrogate_rates_competing([Pareto(k_w, a_w), Pareto(k_w, b_w)])
        p2_ref = Float64((big(a_w) / big(b_w))^big(k_w) / 2)
        @test sr_p.probs ≈ [1.0 - p2_ref, p2_ref] atol = 1e-12
    end

    @testset "R27-L1, R27-L2, R27-L3: Gradients overflow/underflow/stiffness fixes" begin
        # R27-L1: hybrid_saltation_sensitivity when |1/η| > floatmax
        hs = hybrid_saltation_sensitivity(1e10, -1e-315, 1.0, 1e-315, 0.0, 0.0, 1e303; y0 = 0.0, T = 1e307)
        @test isfinite(hs.dyT_dη) && hs.dyT_dη < 0.0
        @test hs.dyT_dη ≈ -4.934e300 rtol = 1e-2

        # R27-L2: coupled_fd_gradient subnormal objective no underflow
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        p = SellkeProblem(rn, [:S => 3, :I => 2, :R => 0], (0.0, 1.0), [:β => 1.0, :γ => 1.0])
        v(s) = first(Sellke._prob_pvec(s.prob))
        g_sub = coupled_fd_gradient(p, :β, s -> v(s) > 1.0 ? nextfloat(0.0) : 0.0; h = 2.0^-10, n_replicates = 2)
        @test g_sub.gradient ≈ nextfloat(0.0) / (2.0 * 2.0^-10) rtol = 1e-12

        # R27-L3: network_sir_message_passing feasible step with huge rates
        W_big = [0.0 0.0 0.0; 1e308 0.0 0.0; 0.0 1e308 0.0]
        mp = network_sir_message_passing(W_big, zeros(3), [1], (0.0, 1e-309))
        @test isfinite(mp.expected_infected[end])
        @test mp.expected_infected[end] ≈ 0.0998 atol = 1e-2
    end

    @testset "R27-L4, R27-L5, R27-L6: discrete_methods overflow/summation fixes" begin
        # R27-L4: discrete_score_gradient score applied before ldexp
        g_sc = discrete_score_gradient(1, 1, 2.0 * log(2.0), 0.0, 1;
                                       f = s -> s[1] == 0 ? 1e308 : -1e308,
                                       n_replicates = 2, seed = 2)
        @test g_sc.gradient ≈ 1e308 rtol = 1e-12
        @test g_sc.se == 0.0

        # R27-L5: discrete_competing_exit exact sum to 1.0
        ps = [prevfloat(1.0); fill(2.0^-55, 4)]
        res_ce = discrete_competing_exit(ps, 40.0, 0.5)
        @test res_ce.exited && res_ce.dest == 1 && res_ce.residual == 0.0 && isinf(res_ce.h_tot)

        # R27-L6: build_discrete_sir_oracle three-factor derivative product
        dt_b = 1e308
        β_b = 1.5 * log(2.0) / dt_b
        o_b = build_discrete_sir_oracle(1, 2, β_b, 0.0; dt = dt_b)
        row_dγ = o_b.dP[:γ][o_b.initial_index, :]
        @test all(isfinite, row_dγ)
        @test maximum(abs, row_dγ) ≈ 1e308 rtol = 1e-12
    end

    @testset "R27-L7, R27-L9, R27-L12, R27-L13, R27-L14, R27-L15, R27-L16: Remaining Low fixes" begin
        # R27-L7: draw_correlated_traits 1-ULP offset
        tm = DiscreteTraitMixture([0.5, 0.5], [1.0, nextfloat(1.0)], [nextfloat(1.0), 1.0])
        tr = draw_correlated_traits(tm, 2; noise = SellkeNoise(3, 1))
        @test tr.emp_corr ≈ -1.0 atol = 1e-12

        # R27-L9: dwell_laplace(LogNormal(710, 0), 1e-308)
        @test dwell_laplace(LogNormal(710.0, 0.0), 1e-308) ≈ Float64(exp(-big(1e-308) * exp(big(710.0)))) rtol = 1e-12

        # R27-L12: surrogate_rates_competing midpoint overflow
        sr_ov = surrogate_rates_competing([Exponential(1e308), Dirac(1.7e308)])
        p_exp_ref = 1.0 - exp(-1.7)
        @test sr_ov.probs ≈ [p_exp_ref, 1.0 - p_exp_ref] atol = 1e-6
        @test sr_ov.mean_min ≈ 1e308 * p_exp_ref rtol = 1e-6

        # R27-L13: _safe_ccdf(::Truncated) deep lower tail
        d_tr = truncated(Gamma(50.0, 1.0), 0.0, 16.0)
        @test Sellke._safe_ccdf(d_tr, 15.9) ≈ exp(Sellke._safe_logccdf(d_tr, 15.9)) rtol = 1e-12

        # R27-L14: laplace_sellke_ode throws when γ * hs > 2.5
        @test_throws ArgumentError laplace_sellke_ode(HomogeneousSusceptibility(), 0.6, 0.3, (0.0, 1e6); dt = 1e6)

        # R27-L15: compare_interventions aligns OrderStat vs Individual threshold lane
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        p_base = SellkeProblem(rn, [:S => 50, :I => 3, :R => 0], (0.0, 20.0), [:β => 0.02, :γ => 0.5]; equivalence = :counts)
        p_alt  = SellkeProblem(with_sellke(rn; species = [:S => SpeciesSellkeSpec(susceptibility = Dirac(1.0))]),
                               [:S => 50, :I => 3, :R => 0], (0.0, 20.0), [:β => 0.02, :γ => 0.5]; equivalence = :counts)
        cf_cmp = compare_interventions(p_base, p_alt, s -> Float64(s.u[end][3]); n_replicates = 20, seed = 1)
        @test cf_cmp.mean_diff == 0.0 && cf_cmp.se_diff == 0.0

        # R27-L16 (a): SellkeDiscrete network donor choice does not overflow raw κ * w * ι
        rn_2 = @sellke_network begin
            β, S + A --> 2A
            β, S + B --> 2B
            (~ Dirac(10.0)), A --> R
            (~ Dirac(10.0)), B --> R
        end
        net_3 = NetworkContact(3, [(1, 3, 1e10), (2, 3, 1e10)]; directed = true)
        q_net = SellkeProblem(with_sellke(rn_2; species = [:A => SpeciesSellkeSpec(infectivity = Dirac(1e-300)),
                                                           :B => SpeciesSellkeSpec(infectivity = Dirac(1e-300))]),
                              [:S => 1, :A => 1, :B => 1, :R => 0], (0.0, 1.0), [:β => 1e300])
        a_wins = 0
        b_wins = 0
        for rep in 1:40
            s = solve(q_net, SellkeDiscrete(dt = 1.0, contact = net_3, initial_infected = [1, 2]);
                      noise = SellkeNoise(1, rep))
            s.u[end][2] == 2 && (a_wins += 1)
            s.u[end][3] == 2 && (b_wins += 1)
        end
        @test a_wins > 8 && b_wins > 8 && a_wins + b_wins == 40

        # R27-L16 (b): MultiLayer tiny β_l = 5e-324 does not underflow to missing edge
        ml_tiny = MultiLayer(2, [(groups = [[1, 2]], β = 5e-324)])
        q_ml = SellkeProblem(with_sellke(rn; species = [:I => SpeciesSellkeSpec(infectivity = Dirac(1e308))]),
                             [:S => 1, :I => 1, :R => 0], (0.0, 1e18), [:β => 1.0, :γ => 1e-25])
        s_ml_net = solve(q_ml, SellkeNetwork(ml_tiny; initial_infected = [1]); noise = SellkeNoise(1, 1))
        @test s_ml_net.u[end][1] == 0
        s_ml_disc = solve(q_ml, SellkeDiscrete(dt = 1e17, contact = ml_tiny, initial_infected = [1]); noise = SellkeNoise(1, 1))
        @test s_ml_disc.u[end][1] == 0
    end

end
