using Test
using Sellke
using Distributions
using Catalyst
using Graphs
using SciMLBase
using JumpProcesses

# Local minimal Dual matching ForwardDiff 1.5.0 semantics:
# iszero/== check BOTH value and partial; </<= are lexicographical on value then partial.
struct _R23Dual <: Real
    v::Float64
    d::Float64
end
_R23Dual(x::Real) = _R23Dual(Float64(x), 0.0)
_R23Dual(x::_R23Dual) = x
Base.float(x::_R23Dual) = x
Base.Float64(x::_R23Dual) = x.v
Base.promote_rule(::Type{_R23Dual}, ::Type{T}) where {T <: Real} = _R23Dual
Base.convert(::Type{_R23Dual}, x::_R23Dual) = x
Base.convert(::Type{_R23Dual}, x::Real) = _R23Dual(Float64(x), 0.0)
Base.zero(::Type{_R23Dual}) = _R23Dual(0.0, 0.0)
Base.one(::Type{_R23Dual}) = _R23Dual(1.0, 0.0)
Base.iszero(x::_R23Dual) = iszero(x.v) && iszero(x.d)
Base.isfinite(x::_R23Dual) = isfinite(x.v)
Base.isinf(x::_R23Dual) = isinf(x.v)
Base.isnan(x::_R23Dual) = isnan(x.v)
Base.isinteger(x::_R23Dual) = isinteger(x.v)
Base.:(==)(a::_R23Dual, b::_R23Dual) = a.v == b.v && a.d == b.d
Base.:(==)(a::_R23Dual, b::Real) = a.v == b && iszero(a.d)
Base.:(==)(a::Real, b::_R23Dual) = a == b.v && iszero(b.d)
Base.:(<)(a::_R23Dual, b::_R23Dual) = a.v < b.v || (a.v == b.v && a.d < b.d)
Base.:(<)(a::_R23Dual, b::Real) = a < _R23Dual(b)
Base.:(<)(a::Real, b::_R23Dual) = _R23Dual(a) < b
Base.:(<=)(a::_R23Dual, b::_R23Dual) = a < b || a == b
Base.:(<=)(a::_R23Dual, b::Real) = a <= _R23Dual(b)
Base.:(<=)(a::Real, b::_R23Dual) = _R23Dual(a) <= b
Base.abs(a::_R23Dual) = a.v < 0.0 ? _R23Dual(-a.v, -a.d) : _R23Dual(a.v, a.d)
Base.:(+)(a::_R23Dual, b::_R23Dual) = _R23Dual(a.v + b.v, a.d + b.d)
Base.:(-)(a::_R23Dual) = _R23Dual(-a.v, -a.d)
Base.:(-)(a::_R23Dual, b::_R23Dual) = _R23Dual(a.v - b.v, a.d - b.d)
Base.:(*)(a::_R23Dual, b::_R23Dual) = _R23Dual(a.v * b.v, a.v * b.d + a.d * b.v)
Base.:(/)(a::_R23Dual, b::_R23Dual) = _R23Dual(a.v / b.v, (a.d * b.v - a.v * b.d) / (b.v * b.v))
Base.inv(a::_R23Dual) = _R23Dual(inv(a.v), -a.d / (a.v * a.v))
Base.sqrt(a::_R23Dual) = _R23Dual(sqrt(a.v), a.d / (2.0 * sqrt(a.v)))
Base.exp(a::_R23Dual) = (e = exp(a.v); _R23Dual(e, e * a.d))
Base.expm1(a::_R23Dual) = _R23Dual(expm1(a.v), exp(a.v) * a.d)
Base.log(a::_R23Dual) = _R23Dual(log(a.v), a.d / a.v)
Base.log1p(a::_R23Dual) = _R23Dual(log1p(a.v), a.d / (1.0 + a.v))
Base.:(^)(a::_R23Dual, b::_R23Dual) = exp(b * log(a))
Base.:(^)(a::_R23Dual, n::Integer) = _R23Dual(a.v^n, n * a.v^(n - 1) * a.d)
Sellke._primal_f64(x::_R23Dual) = x.v
Sellke._primal_val(x::_R23Dual) = x.v

@testset "Round 23 Regressions" begin

    # -----------------------------------------------------------------------
    # Batch 1: Slice B & Core Solvers
    # -----------------------------------------------------------------------
    @testset "R23-H1: Nonsmooth species-dependent hazard rejected from Level-1" begin
        rn = @sellke_network begin
            ifelse(I > 20, 100.0, 0.0), S --> I, [role = :infection]
            ~ Exponential(1 / γ), I --> R
        end
        prob = SellkeProblem(rn, [:S => 50, :I => 10, :R => 0], (0.0, 2.0), [:γ => 0.1])
        @test prob.report.level !== :final_size
    end

    @testset "R23-H2: Non-infection exit with infectivity-weighted catalyst disqualified from Level-1" begin
        rn = @sellke_network begin
            @species I(t) [infectivity = Gamma(2.0, 0.5)]
            β * I, S --> I, [sellke_role = :infection]
            v * I, S --> V, [sellke_role = :vaccination]
            ~ Exponential(1 / γ), I --> R
        end
        prob = SellkeProblem(rn, [:S => 40, :I => 5, :R => 0, :V => 0], (0.0, 2.0),
                             [:β => 0.05, :v => 0.02, :γ => 0.5])
        @test prob.report.level !== :final_size
    end

    @testset "R23-H3: stratify / stratify_map rejects name collisions" begin
        rn = @sellke_network begin
            β * I / (S + I + R + S_a), S + I --> 2I
            γ, I --> R
            δ, S_a --> R
        end
        # S + :a_b == S_a + :b == S_a_b collides!
        @test_throws ArgumentError stratify_map(rn, :age => [:b, :a_b])
        @test_throws ArgumentError stratify(rn, :age => [:b, :a_b])
    end

    @testset "R23-H4: Checked stoichiometric overflow across solvers" begin
        rn_birth = @reaction_network begin
            r, 0 --> X
        end
        prob_huge = SellkeProblem(rn_birth, [:X => typemax(Int)], (0.0, 1.0), [:r => 100.0])
        @test_throws OverflowError solve(prob_huge, SellkeRTC(); seed = 1)
        @test_throws OverflowError solve(prob_huge, SellkeIndividual(); seed = 1)
        @test_throws OverflowError solve(prob_huge, SellkeHybrid(); seed = 1)
        @test_throws OverflowError solve(prob_huge, SellkeDiscrete(0.05); seed = 1)

        u_ov = [typemax(Int)]
        @test_throws OverflowError Sellke._checked_apply_net!(u_ov, [1 => 1])
    end

    @testset "R23-H5: CHVInversion does not fire threshold early on tiny Λ" begin
        rn = @sellke_network begin
            β * I, S --> I
            ~ Exponential(1 / γ), I --> R
        end
        prob = SellkeProblem(rn, [:S => 1, :I => 1, :R => 0], (0.0, 1.0),
                             [:β => 1e-12, :γ => 1e-12])
        sol = solve(prob, SellkeHybrid(CHVInversion()); seed = 42)
        @test sol.retcode === SciMLBase.ReturnCode.Success
        @test sol.u[end][1] == 1  # S remains 1
    end

    @testset "R23-H6: SellkeHybrid drains simultaneous tied thresholds at exact t_limit" begin
        rn = @sellke_network begin
            β * I, S --> I
            ~ Dirac(10.0), I --> R
        end
        prob_long = SellkeProblem(rn, [:S => 2, :I => 1, :R => 0], (0.0, 10.0), [:β => 1.0])
        sol_ind = solve(prob_long, SellkeIndividual(); seed = 7)
        idx1 = findfirst(u -> u[1] < 2, sol_ind.u)
        @test idx1 !== nothing
        t1 = sol_ind.t[idx1]
        prob_exact = SellkeProblem(rn, [:S => 2, :I => 1, :R => 0], (0.0, t1), [:β => 1.0])
        sol_hyb = solve(prob_exact, SellkeHybrid(); seed = 7)
        @test sol_hyb.u[end][1] <= 1
    end

    @testset "R23-M1: CalendarTimeInversion catches exact terminal crossing" begin
        rn = @sellke_network begin
            β * I, S --> I
            ~ Dirac(10.0), I --> R
        end
        prob_long = SellkeProblem(rn, [:S => 1, :I => 1, :R => 0], (0.0, 10.0), [:β => 1.0])
        sol_ref = solve(prob_long, SellkeIndividual(); seed = 11)
        idx1 = findfirst(u -> u[1] == 0, sol_ref.u)
        @test idx1 !== nothing
        t1 = sol_ref.t[idx1]
        prob_exact = SellkeProblem(rn, [:S => 1, :I => 1, :R => 0], (0.0, t1), [:β => 1.0])
        sol_cal = solve(prob_exact, SellkeHybrid(CalendarTimeInversion()); seed = 11)
        @test sol_cal.retcode === SciMLBase.ReturnCode.Success
        @test sol_cal.u[end][1] == 0
    end

    @testset "R23-M2: Rank-one certification rejects conflicting destination support" begin
        # Two autonomous donors I1, I2; I1 routes S->E1 (rate 1.0) and S->E2 (rate 0.0),
        # while I2 routes S->E1 (rate 1.0) and S->E2 (rate 1e-11) — zero vs nonzero support conflict!
        rn = @sellke_network begin
            b11 * I1 + b21 * I2, S --> E1
            b22 * I2, S --> E2
            ~ Exponential(1.0), I1 --> R
            ~ Exponential(1.0), I2 --> R
            ~ Exponential(1.0), E1 --> R
            ~ Exponential(1.0), E2 --> R
        end
        prob = SellkeProblem(rn, [:S => 10, :I1 => 1, :I2 => 1, :E1 => 0, :E2 => 0, :R => 0],
                             (0.0, 2.0), [:b11 => 1.0, :b21 => 1.0, :b22 => 1e-11])
        @test prob.report.level !== :final_size
    end

    @testset "R23-M3: _safe_scaled_div avoids overflow in Float64 and Dual" begin
        # (1e308 / 0.5) * exp(-0.5) = 2e308 * exp(-0.5) ≈ 1.213e308 is finite in Float64!
        v = Sellke._safe_scaled_div(1e308, 0.5, 0.5)
        @test isfinite(v) && isapprox(v, 1e308 * (2.0 * exp(-0.5)); rtol = 1e-14)
        # Dual partial should remain finite and exact: (a/b)*exp(-1.0)
        x = _R23Dual(1e200, 1.0)
        y = _R23Dual(1e200, 0.0)
        dv = Sellke._safe_scaled_div(x, y, 1.0)
        @test isfinite(dv.v) && isapprox(dv.v, exp(-1.0); rtol = 1e-14)
        @test isfinite(dv.d) && isapprox(dv.d, exp(-1.0) * 1e-200; rtol = 1e-12)
    end

    @testset "R23-M4: Zero-weight Dirac(Inf) branch does not zero other branches" begin
        rn = @sellke_network begin
            @branch I begin
                0.0, ~ Dirac(Inf), I --> R1
                1.0, ~ Exponential(2.0), I --> R2
            end
        end
        prob = SellkeProblem(rn, [:I => 10, :R1 => 0, :R2 => 0], (0.0, 50.0), Pair{Symbol, Float64}[])
        sol = solve(prob, SellkeIndividual(); seed = 1)
        @test sol.u[end][3] == 10  # All 10 went to R2
        @test sol.u[end][2] == 0
    end

    @testset "R23-M5: simulate_rtc appends last valid state on MaxIters with saveat" begin
        rn = @reaction_network begin
            k, S --> I
        end
        prob = SellkeProblem(rn, [:S => 100, :I => 0], (0.0, 10.0), [:k => 10.0])
        sol = solve(prob, SellkeRTC(); seed = 1, maxevents = 5, saveat = [5.0, 10.0])
        @test sol.retcode === SciMLBase.ReturnCode.MaxIters
        @test !isempty(sol.t)
        @test sol.u[end][2] == 5
    end

    @testset "R23-M6: Network hazard avoids underflow in κ_c * ι before large edge weight w" begin
        net = NetworkContact(2, [[(2, 1e308)], Tuple{Int, Float64}[]])
        rn = @sellke_network begin
            @species S(t) [susceptibility = Dirac(1e30)]
            @species I(t) [infectivity = Dirac(1e-165)]
            β * I, S --> I
            ~ Dirac(1.0), I --> R
        end
        prob = SellkeProblem(rn, [:S => 1, :I => 1, :R => 0], (0.0, 1.0), [:β => 1e-165])
        # Net per-edge hazard = 1e-165 * 1e308 * 1e-165 * 1e30 = 1e8 -> node 2 MUST be infected!
        sol = solve(prob, SellkeNetwork(net; initial_infected = [1]); seed = 1)
        @test sol.retcode === SciMLBase.ReturnCode.Success
        @test sol.u[end][1] == 0
    end

    @testset "R23-M7: Subnormal susceptibility does not become permanent immunity" begin
        rn = @sellke_network begin
            @species S(t) [susceptibility = Dirac(1e-310)]
            β * I, S --> I
            ~ Dirac(1.0), I --> R
        end
        # α = 1e-310, β = 1e308, I = 1000 -> total hazard = 1e311 -> α * Λ = 10.0 >> Q ~ Exp(1)
        prob_fs = SellkeProblem(rn, [:S => 5, :I => 1000, :R => 0], (0.0, 10.0), [:β => 1e308])
        fs = final_size(prob_fs; seed = 1)
        @test fs.final_size[:S] > 0

        prob_ind = SellkeProblem(rn, [:S => 5, :I => 1000, :R => 0], (0.0, 2.0), [:β => 1e308])
        sol_ind = solve(prob_ind, SellkeIndividual(); seed = 1)
        @test sol_ind[:S][end] < 5

        prob_disc = SellkeProblem(rn, [:S => 5, :I => 1000, :R => 0], (0.0, 2.0), [:β => 1e308])
        sol_disc = solve(prob_disc, SellkeDiscrete(0.1); seed = 1)
        @test sol_disc[:S][end] < 5
    end

    @testset "R23-M8: Scaled effective infectivity avoids u_eff overflow + e1 clamp 1023" begin
        rn = @sellke_network begin
            @species I(t) [infectivity = Dirac(1e308)]
            β * I, S --> I
            ~ Dirac(1.0), I --> R
        end
        # 2 donors each with infectivity 1e308 (sum 2e308 overflows raw Float64!) and β = 1e-307 -> net hazard = 20.0!
        prob = SellkeProblem(rn, [:S => 5, :I => 2, :R => 0], (0.0, 1.0), [:β => 1e-307])
        sol_ind = solve(prob, SellkeIndividual(); seed = 1)
        @test sol_ind.retcode === SciMLBase.ReturnCode.Success
        @test sol_ind[:S][end] == 0

        sol_hyb = solve(prob, SellkeHybrid(); seed = 1)
        @test sol_hyb.retcode === SciMLBase.ReturnCode.Success
        @test sol_hyb[:S][end] == 0

        sol_disc = solve(prob, SellkeDiscrete(0.1); seed = 1)
        @test sol_disc.retcode === SciMLBase.ReturnCode.Success
        @test sol_disc[:S][end] == 0
    end

    @testset "R23-M9: SellkeDiscrete 3-factor pressure product avoids underflow" begin
        val = Sellke._fs_safe_prod3_exp(1e-200, 1e-200, 1e300, 1000)
        @test isfinite(val) && val > 0.0
        @test isapprox(val, ldexp(1e-100, 1000); rtol = 1e-12)
    end

    @testset "R23-M10: beta_interval saturates to floatmax(Float64)" begin
        rn = @sellke_network begin
            β * I, S --> I
            ~ Dirac(1.0), I --> R
        end
        bi = beta_interval(rn, [:S => 10, :I => 1, :R => 0], [:β => 1.0], 0, SellkeNoise(1, 1); param = :β)
        @test bi.lo == 0.0 && isfinite(bi.hi) && bi.hi > 0.0
    end

    @testset "R23-M11: _prior_interval_mass_and_sample stays inside [lo, hi) on far-tail discrete prior" begin
        d = truncated(Binomial(1000, 0.01), 500, 1000)
        mass, x = Sellke._prior_interval_mass_and_sample(d, 500.0, 600.0, 0.5)
        @test isfinite(mass) && mass > 0.0
        @test 500.0 <= x < 600.0
    end

    @testset "R23-M15: Commutative AddEffect deltas are order-independent under cancellation" begin
        a1 = add_param(:β, 1e16; during = (1.0, 2.0))
        a2 = add_param(:β, -1e16; during = (1.0, 2.0))
        a3 = add_param(:β, 1.0; during = (1.0, 2.0))
        v1 = Sellke._apply_param_atoms_to_value(0.0, [a1, a2, a3], :compose)
        v2 = Sellke._apply_param_atoms_to_value(0.0, [a1, a3, a2], :compose)
        v3 = Sellke._apply_param_atoms_to_value(0.0, [a3, a1, a2], :compose)
        @test v1 == 1.0
        @test v2 == 1.0
        @test v3 == 1.0
    end

    @testset "R23-L1: _is_valid_nonneg_int accepts exact BigFloat(typemax(Int))" begin
        bf_max = BigFloat(typemax(Int); precision = 256)
        @test Sellke._is_valid_nonneg_int(bf_max) == true
        @test Sellke._is_valid_nonneg_int(bf_max + BigFloat(1; precision = 256)) == false
    end

    @testset "R23-L2: sol(-0.0) does not throw BoundsError" begin
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 10, :I => 1, :R => 0], (0.0, 5.0), [:β => 0.1, :γ => 0.5])
        sol = solve(prob, SellkeRTC(); seed = 1)
        @test sol(-0.0) == sol(0.0)
        sol_s = solve(prob, SellkeRTC(); seed = 1, saveat = [0.0, 2.5, 5.0])
        @test sol_s(-0.0) == sol_s(0.0)
    end

    @testset "R23-L3: _quantize_dwell_to_grid avoids NaN on overflowing τ/dt" begin
        q = Sellke._quantize_dwell_to_grid(1.0, 1e-310, :ceil)
        @test isfinite(q) && q == 1.0
    end

    @testset "R23-L4: _eval_observed_series does not fire intervention early at prevfloat(t_iv)" begin
        rn = @sellke_network begin
            @observables begin
                rate_obs ~ S * β
            end
            β * I, S --> I
            ~ Exponential(1 / γ), I --> R
        end
        iv = ScheduledIntervention(1.0, [:β => 10.0])
        prob = SellkeProblem(rn, [:S => 10, :I => 1, :R => 0], (0.0, 2.0), [:β => 0.1, :γ => 0.5];
                             interventions = [iv])
        sol = solve(prob, SellkeHybrid(); seed = 1, saveat = [0.0, prevfloat(1.0), 1.0, 2.0])
        vals = sol[:rate_obs]
        s_vals = sol[:S]
        @test isapprox(vals[2], s_vals[2] * 0.1; rtol = 1e-12)
        @test isapprox(vals[3], s_vals[3] * 10.0; rtol = 1e-12)
    end

    @testset "R23-D3: @sellke_network docstring accurately scopes surrogate guarantee" begin
        doc = string(@doc @sellke_network)
        @test occursin("single-exit", doc) || occursin("@branch", doc)
    end

    # -----------------------------------------------------------------------
    # Batch 2: Slice A, Tree, Converters & Extensions
    # -----------------------------------------------------------------------
    @testset "R23-H7 & R23-M16 & R23-M17: lowrank_epn H rescaling, constant trait corr, ldexp order" begin
        # R23-M16: constant traits should report emp_corr == 0.0 (not 1.0)
        t_const = GaussianCopulaTraits(Dirac(1.0), Dirac(1.0), 0.5)
        tr_const = draw_correlated_traits(t_const, 100; noise = SellkeNoise(1, 1))
        @test tr_const.emp_corr == 0.0

        # R23-H7: simulate_correlated_traits returns unshifted sol.H even for extreme susceptibility scale
        t_ext = GaussianCopulaTraits(Dirac(1e-200), Dirac(1.0), 0.0)
        sol_h = simulate_correlated_traits(t_ext, 9, 1, 1e200, Dirac(1.0), (0.0, 2.0);
                                           noise = SellkeNoise(1, 1))
        @test isfinite(sol_h.H[end]) && sol_h.H[end] > 1e198

        # R23-M17: large B[i] * small m_ratio should not overflow before ldexp
        t_bigb = GaussianCopulaTraits(Dirac(1.0), Dirac(1e305), 0.0)
        sol_b = simulate_correlated_traits(t_bigb, 4, 1, 1e-305, Dirac(1.0), (0.0, 2.0);
                                           noise = SellkeNoise(1, 1))
        @test all(isfinite, sol_b.H)
    end

    @testset "R23-H15: _FenwickPool rescales cleanly on dominant donor removal & subnormal total" begin
        fp = Sellke._FenwickPool(2)
        Sellke._fenwick_insert!(fp, 1, 1e300)
        Sellke._fenwick_insert!(fp, 2, 1.0)
        Sellke._fenwick_remove!(fp, 1)
        @test ldexp(fp.total, fp.scale_exp) ≈ 1.0 rtol = 1e-12
        @test Sellke._fenwick_sample(fp, 0.5) == 2

        fp2 = Sellke._FenwickPool(2)
        Sellke._fenwick_insert!(fp2, 1, 1e300)
        Sellke._fenwick_insert!(fp2, 2, 1e-50)
        Sellke._fenwick_remove!(fp2, 1)
        @test ldexp(fp2.total, fp2.scale_exp) ≈ 1e-50 rtol = 1e-12
        @test Sellke._fenwick_sample(fp2, 0.5) == 2
    end

    @testset "R23-M18: Duplicate prior names rejected in discrete_episode_mcmc and sellke_sobol" begin
        rn = @sellke_network begin
            β * I, S --> I
            ~ Exponential(1 / γ), I --> R
        end
        prob = SellkeProblem(rn, [:S => 10, :I => 1, :R => 0], (0.0, 2.0), [:β => 0.1, :γ => 0.5])
        dup_priors = [:β => Uniform(0.05, 0.2), :β => Uniform(0.05, 0.2)]
        @test_throws ArgumentError sellke_sobol(prob, dup_priors, s -> Float64(s.u[end][3]);
                                                n_samples = 4, seed = 1)
        @test_throws ArgumentError discrete_episode_mcmc(prob, dup_priors, s -> 0.0;
                                                         dt = 0.5, n_samples = 2, burnin = 0, seed = 1)
    end

    @testset "R23-M19: SellkeChainBinomial rejects user callbacks and unknown kwargs" begin
        rn = @sellke_network begin
            β * I / (S + I + R), S --> I
            ~ Exponential(1 / γ), I --> R
        end
        prob = SellkeProblem(rn, [:S => 20, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.5, :γ => 0.2])
        dprob = DiscreteProblem(prob; dt = 0.5)
        @test_throws ArgumentError solve(dprob, SellkeChainBinomial(); callback = DiscreteCallback((u, t, i) -> false, i -> nothing))
        @test_throws ArgumentError solve(dprob, SellkeChainBinomial(); bogus_kwarg = 123)
    end

    @testset "R23-L5: _moment_matched_erlang scale-free CV and finite rate check" begin
        d_tiny = Gamma(4.0, 1e-310)
        @test_throws ArgumentError Sellke._moment_matched_erlang(d_tiny)
        k, rate = Sellke._moment_matched_erlang(Gamma(4.0, 0.5))
        @test k == 4 && isapprox(rate, 2.0; rtol = 1e-12)
    end

    @testset "R23-L6: TwicePrecision range grids in waning_flln, volterra_limits, laplace_renewal" begin
        res_l = laplace_renewal_trajectory(HomogeneousSusceptibility(), 0.5, Exponential(2.0), (0.0, 1.0); dt = 0.1)
        @test res_l.t[1] == 0.0 && res_l.t[end] == 1.0
        wf = waning_flln(0.5, Exponential(2.0), ExponentialWaning(0.2), (0.0, 1.0); dt = 0.1)
        @test wf.t[1] == 0.0 && wf.t[end] == 1.0
    end

    @testset "R23-L8: JumpProcessesExt rejects dropped Sellke kwargs" begin
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 20, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.05, :γ => 0.2])
        @test_throws ArgumentError solve(prob, JumpProcesses.Direct(); initial_condition = :stationary)
        @test_throws ArgumentError solve(prob, JumpProcesses.Direct(); equivalence = :macro)
        @test_throws ArgumentError solve(prob, JumpProcesses.Direct(); exit_grouping = :independent)
        @test_throws ArgumentError solve(prob, JumpProcesses.Direct(); counter_species = [:C])
        @test_throws ArgumentError solve(prob, JumpProcesses.Direct(); allow_shed_species = true)
    end

    @testset "R23-L11: Far-tail Truncated discrete distribution mass in volterra_limits" begin
        d = truncated(Poisson(1.0), 300, 310)
        @test Sellke._atom_prob_comp(d, 300.0) > 0.99
        rn = @sellke_network begin
            β * I / (S + I + R), S --> I
            ~ truncated(Poisson(1.0), 300, 310), I --> R
        end
        prob = SellkeProblem(rn, [:S => 90, :I => 10, :R => 0], (0.0, 5.0), [:β => 0.1])
        vf = to_volterra_flln(prob; dt = 0.5)
        @test all(isfinite, vf.u[1])
    end

    # -----------------------------------------------------------------------
    # Batch 3: Slice C Math, Distributions, Laplace, Observations, Diagnostics, DSA & AD
    # -----------------------------------------------------------------------
    @testset "R23-H8: _safe_logsurv_inclusive preserves far-tail discrete atoms" begin
        d = Poisson(1.0)
        ls = Sellke._safe_logsurv_inclusive(d, 400.0)
        @test isfinite(ls)
        @test isapprox(ls, Distributions.logpdf(d, 400); atol = 1e-2)
    end

    @testset "R23-H9: Far-tail Truncated discrete logccdf / inv_logccdf / atoms" begin
        d_hi = truncated(Poisson(1.0), 300, 305)
        @test isfinite(Sellke._safe_logccdf(d_hi, 300.0))
        q_hi = Sellke._inv_logccdf_safe(d_hi, log(0.5))
        @test 300.0 <= q_hi <= 305.0

        d_lo = truncated(Binomial(1000, 0.99), 0, 5)
        @test isfinite(Sellke._safe_logccdf(d_lo, 4.0))
        q_lo = Sellke._inv_logccdf_safe(d_lo, log(0.5))
        @test 0.0 <= q_lo <= 5.0
        atoms = Float64[]
        Sellke._collect_discrete_atoms!(atoms, UnivariateDistribution[d_lo], 5.0, 0.0)
        @test !isempty(atoms)
    end

    @testset "R23-H10: Analytical Pareto tail integral for competing Pareto clocks" begin
        res = Sellke.surrogate_rates_competing([Pareto(0.6, 1.0), Pareto(0.6, 1.0)])
        @test isapprox(res.rates[1], 1.0 / 12.0; rtol = 1e-6)
        @test isapprox(res.rates[2], 1.0 / 12.0; rtol = 1e-6)

        res_near1 = Sellke.surrogate_rates_competing([Pareto(0.5005, 1.0), Pareto(0.5005, 1.0)])
        @test isapprox(res_near1.rates[1], 1.0 / 2002.0; rtol = 1e-5)
    end

    @testset "R23-H11 & R23-D2: DSA integrates (H, logI) cleanly without subnormal stall + docstring" begin
        spec = Sellke.Experimental.DSASpec(100.0, 1.0, 100.0)
        res = Sellke.Experimental._dsa_survival_curve_internal(spec, [0.5, 1.0, 2.0])
        @test all(isfinite, res.cum_hazard)
        @test all(isfinite, res.log_infection_density)
        @test res.cum_hazard[end] > 1000.0
        @test isapprox(res.log_infection_density[end], log(100.0) - res.cum_hazard[end] + log(res.I[end]); rtol = 1e-12)
        ll = Sellke.Experimental.dsa_loglikelihood(spec, [0.5, 1.0], 2.0)
        @test isfinite(ll)
        @test occursin("dsa_survival_curve", string(@doc Sellke.Experimental.dsa_survival_curve))
    end

    @testset "R23-H12: _logpmf_binomial Stirling branch avoids cancellation on skewed (y, n-y)" begin
        y = 1.0e12
        ny = 2000.0
        n = y + ny
        p = (y + 10.0) / n
        lp = Sellke._logpmf_binomial(y, n, p)
        bf_n = BigFloat(n); bf_y = BigFloat(y); bf_ny = BigFloat(ny); bf_p = (bf_y + BigFloat(10)) / bf_n
        bf_ref = Float64(Sellke.SpecialFunctions.loggamma(bf_n + 1) -
                         Sellke.SpecialFunctions.loggamma(bf_y + 1) -
                         Sellke.SpecialFunctions.loggamma(bf_ny + 1) +
                         bf_y * log(bf_p) + bf_ny * log1p(-bf_p))
        @test isapprox(lp, bf_ref; atol = 1e-8)
    end

    @testset "R23-H13: _summarize_counterfactual scale-separated & NaN-safe" begin
        r_ext = Sellke._summarize_counterfactual([-1.5e308, 1.5e308], [1.5e308, -1.5e308])
        @test isapprox(r_ext.corr, -1.0; atol = 1e-12)
        @test isapprox(r_ext.vrf, 0.5; rtol = 1e-12)

        r_nan = Sellke._summarize_counterfactual([1.0, NaN], [2.0, 3.0])
        @test isnan(r_nan.se_diff)
        @test isnan(r_nan.corr)
        @test isnan(r_nan.vrf)
    end

    @testset "R23-H14: Cancellation-free _laplace_surv_drop & relative convergence in laplace_renewal_trajectory" begin
        for m in [
            InverseGaussianFrailty(2.0; mean_a = 1.0),
            MultiHitThreshold(Gamma(2.0, 1.0)),
            DegreePGF(Geometric(0.3)),
            DegreePGF(NegativeBinomial(3.0, 0.4)),
            DegreePGF(DiscreteNonParametric([1, 2, 5], [0.5, 0.3, 0.2])),
        ]
            drop = Sellke._laplace_surv_drop(m, 1e-18)
            @test drop > 0.0 && isfinite(drop)
        end
        res = laplace_renewal_trajectory(InverseGaussianFrailty(1.0; mean_a = 1.0), 2.0, Exponential(1.0), (0.0, 5.0);
                                         S0 = 1.0, I0 = 1e-20, dt = 0.05)
        @test res.H[end] > 1e-18
        @test res.I[end] > 1e-19
    end

    @testset "R23-M12 & R23-M13: GammaFrailty subnormal Dual AD & large mean_a derivative" begin
        m1 = GammaFrailty(1.0; mean_a = 1e-20)
        s_dual = survival_laplace(m1, _R23Dual(1e-310, 1.0))
        @test isfinite(s_dual.v) && isapprox(s_dual.v, 1.0; rtol = 1e-15)
        @test isfinite(s_dual.d) && isapprox(s_dual.d, -1e-20; rtol = 1e-12)

        m2 = GammaFrailty(1.0; mean_a = 1e300)
        d_val = survival_laplace_deriv(m2, 1e-100)
        @test isapprox(d_val, -1e-100; rtol = 1e-12)
    end

    @testset "R23-M14: Poisson & NegativeBinomial zero-observation Dual partials on underflowing mean" begin
        obs_p = PoissonReporting(_R23Dual(1e-200, 1.0); background = 0.0)
        ll_p = observation_loglikelihood(obs_p, [1e-200], [0])
        @test isapprox(ll_p.v, 0.0; atol = 1e-300)
        @test isapprox(ll_p.d, -1e-200; rtol = 1e-12)

        obs_nb = NegativeBinomialReporting(_R23Dual(1e-200, 1.0), 2.0; background = 0.0)
        ll_nb = observation_loglikelihood(obs_nb, [1e-200], [0])
        @test isapprox(ll_nb.v, 0.0; atol = 1e-300)
        @test isapprox(ll_nb.d, -1e-200; rtol = 1e-12)

        obs_nb_bg = NegativeBinomialReporting(1e-200, 2.0; background = _R23Dual(0.0, 1.0))
        ll_nb_bg = observation_loglikelihood(obs_nb_bg, [1e-200], [0])
        @test isapprox(ll_nb_bg.d, -1.0; rtol = 1e-12)
    end

    @testset "R23-M20: _snap_atom_t, _collect_discrete_atoms!, _affine_inv_snap" begin
        d_ls = 1.0 + 0.3 * Poisson(2.0)
        t_atom = 1.0 + 0.3 * 3.0
        @test Sellke._snap_atom_t(d_ls, t_atom + 1e-14, 1e-12) == t_atom
        z_snapped = Sellke._affine_inv_snap(prevfloat(t_atom), 1.0, 0.3, Poisson(2.0))
        @test 1.0 + 0.3 * z_snapped <= prevfloat(t_atom) || isapprox(1.0 + 0.3 * z_snapped, prevfloat(t_atom); atol = 2eps(t_atom))
    end

    @testset "R23-M21: _add_scaled_h! handles Inf dwell/weight cleanly in lowrank_final_size" begin
        lr = Sellke.Experimental.LowRankMixing(ones(3, 1), ones(3, 1))
        res = Sellke.Experimental.lowrank_final_size(lr, [1], Dirac(Inf); noise = SellkeNoise(1, 1))
        @test res.total_ever_infected == 3
        @test res.hazard_coords[1] == Inf
    end

    @testset "R23-M22 & R23-L10: _gamma_logq_ad tiny shape & _logcdf_inclusive_ad deep left tail" begin
        lq = Sellke._gamma_logq_ad(1e-16, 0.5)
        @test isfinite(lq)
        @test isapprox(lq, log(1e-16 * 0.5597735947761608); rtol = 1e-8)

        lq2 = Sellke._gamma_logq_ad(1e-4, 0.8)
        @test isfinite(lq2)
        @test isapprox(lq2, Distributions.logccdf(Gamma(1e-4, 1.0), 0.8); rtol = 1e-10)

        lc = Sellke._logcdf_inclusive_ad(Gamma(5.0, 1.0), 1e-80)
        @test isfinite(lc)
        @test isapprox(lc, Distributions.logcdf(Gamma(5.0, 1.0), 1e-80); rtol = 1e-12)
    end

    @testset "R23-M23: _log_dwell_lr Weibull x=0 & _summarize_rare_estimates NaN/vrf" begin
        lr0 = Sellke._log_dwell_lr(Weibull(2.0, 1.0), Weibull(2.0, 2.0), 0.0)
        @test isapprox(lr0, 2.0 * log(2.0); rtol = 1e-12)

        res_nan = Sellke._summarize_rare_estimates([NaN, -10.0], :rb_esscher, 0.5, 5)
        @test isnan(res_nan.prob) && isnan(res_nan.se) && isnan(res_nan.vrf_vs_mc)

        res_rare = Sellke._summarize_rare_estimates([-400.0, -400.5, -401.0, -400.2], :rb_esscher, 0.5, 5)
        @test isfinite(res_rare.vrf_vs_mc) && res_rare.vrf_vs_mc > 0.0
    end

    @testset "R23-M24: auxiliary_path_gradient throws DomainError on non-finite enabled propensity" begin
        rn = @reaction_network begin
            k, S --> I
        end
        prob = SellkeProblem(rn, [:S => 10, :I => 0], (0.0, 1.0), [:k => 1e308])
        @test_throws DomainError auxiliary_path_gradient(prob, :k, u -> Float64(u[2]); n_replicates = 2, seed = 1)
    end

    @testset "R23-L7: _to_unconstrained wide-span halving avoids Inf" begin
        b = Sellke._PriorBijection(-1e308, 1e308)
        z = Sellke._to_unconstrained(b, 0.9e308)
        @test isfinite(z) && isapprox(z, log(19.0); rtol = 1e-12)
    end

    @testset "R23-L9: weibull_mean_cv accurate near cv = 1e-5..1e-8" begin
        for cv in (1e-5, 1e-6, 1e-7, 1e-8)
            d = weibull_mean_cv(5.0, cv)
            @test isapprox(Distributions.mean(d), 5.0; rtol = 1e-10)
            α_bf = BigFloat(Distributions.shape(d); precision = 256)
            g1 = Sellke.SpecialFunctions.gamma(1 + 1 / α_bf)
            g2 = Sellke.SpecialFunctions.gamma(1 + 2 / α_bf)
            exact_cv = Float64(sqrt(g2 - g1^2) / g1)
            @test isapprox(exact_cv, cv; rtol = 1e-10)
        end
    end

    @testset "R23-L12: _ball_laplace_bigfloat handles LocationScale with σ == 0" begin
        d0 = Distributions.LocationScale(2.5, 0.0, Dirac(Inf); check_args = false)
        ϕ, exact = Sellke._ball_laplace_bigfloat(d0)
        @test exact == true
        @test isapprox(Float64(ϕ(BigFloat(0.4))), exp(-1.0); rtol = 1e-14)
    end

    @testset "R23-D1: _sample_autonomous_hop_int docstring attached to right function" begin
        doc = string(@doc Sellke._sample_autonomous_hop_int)
        @test occursin("autonomous", lowercase(doc)) || occursin("hop", lowercase(doc))
    end

end
