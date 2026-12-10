using Test
using Distributions
using Statistics
using Sellke

@testset "Milestone 2 — Philox4x64 SellkeNoise & Quantile Dwell Mapping" begin

    @testset "1. Official Random123 Philox4x64-10 KAT golden vectors" begin
        # Vector 1: all zeros counter and key
        v_zero = philox4x64_10(UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0))
        @test v_zero == (0x16554d9eca36314c, 0xdb20fe9d672d0fdc, 0xd7e772cee186176b, 0x7e68b68aec7ba23b)

        # Vector 2: all ones (0xffffffffffffffff) counter and key
        ff = 0xffffffffffffffff
        v_ones = philox4x64_10(ff, ff, ff, ff, ff, ff)
        @test v_ones == (0x87b092c3013fe90b, 0x438c3c67be8d0224, 0x9cc7d7c69cd777b6, 0xa09caebf594f0ba0)

        # Vector 3: pi-digits counter and key
        v_pi = philox4x64_10(0x243f6a8885a308d3, 0x13198a2e03707344,
                             0xa4093822299f31d0, 0x082efa98ec4e6c89,
                             0x452821e638d01377, 0xbe5466cf34e90c6c)
        @test v_pi == (0xa528f45403e61d95, 0x38c72dbd566e9788, 0xa5a1610e72fd18b5, 0x57bd43b5e52b7fe6)

        # Zero heap allocation check (warmed up)
        f_alloc(c0, k0) = @allocated philox4x64_10(c0, UInt64(1), UInt64(2), UInt64(3), k0, UInt64(4))
        f_alloc(UInt64(0), UInt64(0))
        @test f_alloc(UInt64(7), UInt64(9)) == 0
    end

    @testset "2. Open-interval uniform53, exponential, invlogccdf & monotonicity" begin
        @test uniform53(UInt64(0)) > 0.0
        @test uniform53(typemax(UInt64)) < 1.0
        @test uniform53(UInt64(0)) == 2.0^-53
        @test uniform53(typemax(UInt64)) == 1.0 - 2.0^-53
        @test uniform53(0x123456789abcdef0) + uniform53(~0x123456789abcdef0) == 1.0

        noise = SellkeNoise(42, 7)

        # Statistical check on 50,000 unit exponentials
        M = 50_000
        es = [draw_exp(noise, LANE_Q_ORD, 1, 0, k) for k in 1:M]
        @test all(>(0.0), es)
        @test all(isfinite, es)
        @test abs(mean(es) - 1.0) < 0.02
        @test abs(var(es) - 1.0) < 0.04

        # Monotone coupling across Gamma, Weibull, LogNormal, Exponential scales
        for step in 1:50
            @test draw_dwell(noise, Exponential(1.0), 1, 0, step) <
                  draw_dwell(noise, Exponential(2.0), 1, 0, step)
            @test draw_dwell(noise, Gamma(3.0, 1.0), 1, 0, step) <
                  draw_dwell(noise, Gamma(3.0, 2.0), 1, 0, step)
            @test draw_dwell(noise, Weibull(2.0, 1.0), 1, 0, step) <
                  draw_dwell(noise, Weibull(2.0, 3.0), 1, 0, step)
            @test draw_dwell(noise, LogNormal(0.0, 0.5), 1, 0, step) <
                  draw_dwell(noise, LogNormal(1.0, 0.5), 1, 0, step)
            @test draw_dwell(noise, Dirac(4.25), 1, 0, step) == 4.25
        end

        # Upper-tail precision of invlogccdf(d, -E) vs naive quantile at extreme E = 35.0
        # At E = 35, 1 - exp(-35) rounds to 1.0 in Float64 so quantile(d, 1 - exp(-35)) == Inf,
        # whereas invlogccdf(Gamma(3, 2), -35.0) stays finite and exact!
        val_tail = Sellke._inv_dwell(Gamma(3.0, 2.0), 35.0, 1.0 - 1e-16)
        @test isfinite(val_tail)
        @test isapprox(logccdf(Gamma(3.0, 2.0), val_tail), -35.0; atol = 1e-10)
    end

    @testset "3. Lane isolation, permutation bijection & thread invariance" begin
        noise = SellkeNoise(1234, 5)
        w1 = philox_word(noise, LANE_Q_ORD, UInt64(1), UInt64(0), 1)
        w2 = philox_word(noise, LANE_Q_IND, UInt64(1), UInt64(0), 1)
        w3 = philox_word(noise, LANE_DWELL, UInt64(1), UInt64(0), 1)
        @test w1 != w2 && w1 != w3 && w2 != w3

        # Permutation is a valid bijection on 1:n and deterministic
        p1 = draw_permutation(noise, 1, 50)
        p2 = draw_permutation(noise, 1, 50)
        @test p1 == p2
        @test sort(p1) == collect(1:50)
        @test p1 != collect(1:50)

        # Thread invariance across replicates
        serial = [draw_exp(SellkeNoise(99, r), LANE_Q_ORD, 1, 0, 5) for r in 1:64]
        threaded = Vector{Float64}(undef, 64)
        Threads.@threads for r in 1:64
            threaded[r] = draw_exp(SellkeNoise(99, r), LANE_Q_ORD, 1, 0, 5)
        end
        @test serial == threaded
    end

end
