#!/usr/bin/env julia
# Strict zero-error-cell verification of Sellke.jl Quarto vignettes via QuartoNotebookRunner.
# Usage:
#   julia --project=vignettes vignettes/verify_vignettes.jl            # verify all 01..29
#   julia --project=vignettes vignettes/verify_vignettes.jl 16 20 21   # verify selected numbers

using QuartoNotebookRunner
using Printf

function _field(obj, key::Symbol, default)
    if obj isa AbstractDict
        return haskey(obj, key) ? obj[key] : get(obj, String(key), default)
    elseif obj isa NamedTuple
        return haskey(obj, key) ? getproperty(obj, key) : default
    else
        return hasproperty(obj, key) ? getproperty(obj, key) : default
    end
end

function verify_vignettes(filter_nums::Vector{Int})
    vdir = @__DIR__
    files = sort(filter(f -> occursin(r"^\d\d_.*\.qmd$", f), readdir(vdir)))
    if !isempty(filter_nums)
        fset = Set(filter_nums)
        files = filter(f -> parse(Int, f[1:2]) in fset, files)
    end
    isempty(files) && error("No vignette files matched.")

    server = QuartoNotebookRunner.Server()
    failures = Tuple{String, Int, String, String}[]
    timings = Tuple{String, Float64, Int}[]

    try
        for f in files
            path = joinpath(vdir, f)
            t0 = time()
            nb = QuartoNotebookRunner.run!(server, path; showprogress = false)
            dt = time() - t0

            code_cells = 0
            file_errors = 0
            stdout_buf = IOBuffer()
            for (ci, cell) in enumerate(_field(nb, :cells, Any[]))
                string(_field(cell, :cell_type, "")) == "code" || continue
                code_cells += 1
                for out in _field(cell, :outputs, Any[])
                    otype = string(_field(out, :output_type, ""))
                    if otype == "error"
                        file_errors += 1
                        ename = string(_field(out, :ename, "Error"))
                        evalue = string(_field(out, :evalue, ""))
                        tb = _field(out, :traceback, String[])
                        tb_str = tb isa AbstractVector ? join(tb, "\n") : string(tb)
                        push!(failures, (f, ci, ename, isempty(tb_str) ? evalue : evalue * "\n" * tb_str))
                    elseif otype == "stream" && string(_field(out, :name, "")) == "stdout"
                        txt = _field(out, :text, "")
                        if txt isa AbstractVector
                            print(stdout_buf, join(txt))
                        else
                            print(stdout_buf, txt)
                        end
                    end
                end
            end

            push!(timings, (f, dt, code_cells))
            status = file_errors == 0 ? "PASS" : "FAIL($(file_errors))"
            @printf("[%s] %-58s (%2d cells, %5.1fs)\n", status, f, code_cells, dt)
            flush(stdout)

            if file_errors > 0
                for (ef, ci, ename, evalue) in failures
                    ef == f || continue
                    println("   ERROR cell $(ci): $(ename): $(first(split(evalue, '\n')))")
                end
                flush(stdout)
            elseif !isempty(filter_nums)
                # Print compact stdout preview when inspecting specific vignettes
                s = strip(String(take!(stdout_buf)))
                if !isempty(s)
                    println("   --- stdout ($(f)) ---")
                    for line in split(s, '\n')
                        println("   | ", line)
                    end
                end
                flush(stdout)
            end
        end
    finally
        QuartoNotebookRunner.close!(server)
    end

    total_t = sum(x -> x[2], timings; init = 0.0)
    println("\n=== Summary: $(length(files) - length(unique(first.(failures))))/$(length(files)) passed, $(length(failures)) cell error(s), $(round(total_t; digits = 1))s total ===")
    if !isempty(failures)
        println("\nDetailed Failures:")
        for (f, ci, ename, evalue) in failures
            println(" - $(f) cell $(ci): $(ename): $(evalue)")
        end
        exit(1)
    end
end

nums = [parse(Int, a) for a in ARGS]
verify_vignettes(nums)
