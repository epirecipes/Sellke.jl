"""
    SellkeMetadataKey

Singleton key for attaching whole-system Sellke metadata onto a `ReactionSystem`
via `ModelingToolkitBase.setmetadata`.

Note (Milestone 0 spike finding on Catalyst 17.2 / ModelingToolkitBase 1.84):
- System-level metadata survives `complete` and `Catalyst.flatten`, but is dropped by
  `extend` and child `compose`.
- Per-reaction `misc` metadata (`Catalyst.hasmisc` / `Catalyst.getmisc`) survives
  `complete`, `flatten`, `extend`, and `compose`.
Therefore, per-reaction Sellke specs are carried in reaction-level metadata, while
`SellkeMetadataKey` stores optional whole-system defaults (preserved across composition
via `sellke_extend`).
"""
struct SellkeMetadataKey end

"""
    SellkeSystemMetadata

Container for optional whole-system Sellke annotations attached via `SellkeMetadataKey`.
"""
struct SellkeSystemMetadata
    reaction_specs::Dict{Symbol, Any}
    species_specs::Dict{Symbol, Any}
    notes::Vector{String}
end

SellkeSystemMetadata(; reaction_specs = Dict{Symbol, Any}(),
                       species_specs = Dict{Symbol, Any}(),
                       notes = String[]) =
    SellkeSystemMetadata(reaction_specs, species_specs, notes)

has_sellke_metadata(rn::ReactionSystem) =
    ModelingToolkitBase.hasmetadata(rn, SellkeMetadataKey)

function get_sellke_metadata(rn::ReactionSystem)
    ModelingToolkitBase.getmetadata(rn, SellkeMetadataKey, nothing)
end

function set_sellke_metadata(rn::ReactionSystem, meta::SellkeSystemMetadata)
    ModelingToolkitBase.setmetadata(rn, SellkeMetadataKey, meta)
end

"""
    sellke_extend(rs1::ReactionSystem, rs2::ReactionSystem)

Extends `rs2` with `rs1` via `ModelingToolkitBase.extend` and merges any system-level
`SellkeSystemMetadata` from both systems (detecting conflicting keys as hard errors).
"""
function sellke_extend(rs1::ReactionSystem, rs2::ReactionSystem)
    merged_sys = ModelingToolkitBase.extend(rs1, rs2)
    m1 = get_sellke_metadata(rs1)
    m2 = get_sellke_metadata(rs2)
    if m1 === nothing && m2 === nothing
        return merged_sys
    elseif m1 === nothing
        return set_sellke_metadata(merged_sys, m2)
    elseif m2 === nothing
        return set_sellke_metadata(merged_sys, m1)
    else
        rx_specs = copy(m2.reaction_specs)
        for (k, v) in m1.reaction_specs
            if haskey(rx_specs, k) && rx_specs[k] != v
                error("Conflicting Sellke reaction metadata for key `$k` during sellke_extend.")
            end
            rx_specs[k] = v
        end
        sp_specs = copy(m2.species_specs)
        for (k, v) in m1.species_specs
            if haskey(sp_specs, k) && sp_specs[k] != v
                error("Conflicting Sellke species metadata for key `$k` during sellke_extend.")
            end
            sp_specs[k] = v
        end
        notes = vcat(m2.notes, m1.notes)
        return set_sellke_metadata(merged_sys, SellkeSystemMetadata(rx_specs, sp_specs, notes))
    end
end
