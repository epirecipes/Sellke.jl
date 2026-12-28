using Test
using Sellke

include("oracles.jl")

const ALL_TEST_FILES = [
    "test_adapter.jl",
    "test_classify.jl",
    "test_rtc.jl",
    "test_noise.jl",
    "test_dsl.jl",
    "test_finalsize.jl",
    "test_individual.jl",
    "test_m2b.jl",
    "test_hybrid.jl",
    "test_network.jl",
    "test_discrete.jl",
    "test_convert.jl",
    "test_experimental.jl",
    "test_regressions.jl",
    "test_clocks_and_ng.jl",
    "test_dsl_v2.jl",
    "test_review_v2_regressions.jl",
    "test_review_v3_regressions.jl",
    "test_review_v4_regressions.jl",
    "test_review_v5_regressions.jl",
    "test_review_v7_regressions.jl",
    "test_theory_advances.jl",
    "test_waning.jl",
    "test_inference_ncp.jl",
    "test_lowrank_epn.jl",
    "test_volterra_limits.jl",
    "test_oracles_gradients_cavity.jl",
    "test_discrete_methods.jl",
    "test_review_v8_regressions.jl",
    "test_review_v9_regressions.jl",
    "test_review_v10_regressions.jl",
    "test_review_v11_regressions.jl",
    "test_review_v12_regressions.jl",
    "test_review_v13_regressions.jl",
    "test_review_v14_regressions.jl",
    "test_review_v15_regressions.jl",
    "test_review_v16_regressions.jl",
    "test_review_v17_regressions.jl",
    "test_review_v18_regressions.jl",
    "test_review_v19_regressions.jl",
    "test_review_v20_regressions.jl",
    "test_review_v21_regressions.jl",
    "test_review_v22_regressions.jl",
    "test_review_v23_regressions.jl",
    "test_review_v24_regressions.jl",
    "test_review_v25_regressions.jl",
    "test_review_v26_regressions.jl",
    "test_review_v27_regressions.jl",
    "test_review_v28_regressions.jl",
    "test_review_v29_regressions.jl",
    "test_review_v30_regressions.jl",
    "test_review_v31_regressions.jl",
    "test_review_v32_regressions.jl",
    "test_review_v33_regressions.jl",
    "test_review_v34_regressions.jl",
    "test_marked_individual.jl",
    "test_remaster_lineage.jl",
    "test_adr009_010_audit_regressions.jl",
    "discrete_surveillance_parity.jl",
    "test_episodes.jl",
    "test_first_reports.jl",
    "test_discrete_branching.jl",
    "test_discrete_s4.jl",
    "test_discrete_structured_s5.jl",
]

selected = isempty(ARGS) ? ALL_TEST_FILES : ARGS

@testset "Sellke.jl" begin
    for f in selected
        include(f)
    end
end
