using Documenter
using Sellke

# Bundle the rendered Quarto vignettes into the Documenter site by copying them
# into `docs/src/vignettes/` (Documenter copies every file there to the build).
# The vignettes are rendered separately (`quarto render` in `vignettes/`, see the
# Documentation workflow); if they are absent the links on `vignettes.md` are left
# as warnings locally.
const SRC = joinpath(@__DIR__, "src")
const VIGNETTES = normpath(joinpath(@__DIR__, "..", "vignettes"))
let copied = 0
    if isdir(VIGNETTES)
        dest = joinpath(SRC, "vignettes")
        for f in sort(filter(f -> endswith(f, ".html") && occursin(r"^\d\d_", f), readdir(VIGNETTES)))
            mkpath(dest)
            cp(joinpath(VIGNETTES, f), joinpath(dest, f); force = true)
            copied += 1
        end
    end
    copied == 0 &&
        @warn "no rendered vignettes found in $(VIGNETTES); run `quarto render` there first"
    @info "bundled $(copied) rendered vignette(s)"
end

DocMeta.setdocmeta!(Sellke, :DocTestSetup, :(using Sellke); recursive = true)

makedocs(;
    sitename = "Sellke.jl",
    modules = [Sellke, Sellke.Experimental],
    authors = "Simon D. W. Frost and contributors",
    repo = Remotes.GitHub("epirecipes", "Sellke.jl"),
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", nothing) == "true",
        edit_link = "main",
        canonical = "https://epirecip.es/Sellke.jl",
        assets = String[],
        size_threshold = 400 * 1024,
        size_threshold_warn = 200 * 1024,
    ),
    pages = [
        "Home" => "index.md",
        "Guides" => [
            "Non-Markovian Epidemic Models" => "vignette_nonmarkovian.md",
            "Coupling, Counterfactuals & Inference" => "vignette_coupling_inference.md",
            "Networks, Households & Hybrid Hazards" => "vignette_networks_hybrid.md",
        ],
        "Vignettes" => "vignettes.md",
        "API Reference" => "api.md",
    ],
    checkdocs = :none,
    warnonly = [:cross_references, :missing_docs],
    linkcheck = false,
)

deploydocs(;
    repo = "github.com/epirecipes/Sellke.jl",
    devbranch = "main",
    push_preview = true,
)
