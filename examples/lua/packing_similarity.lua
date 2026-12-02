-- Packing similarity (COMPACK): do two crystals pack the same way?
--
-- Two acetic acid lattice energy minima, related by an inversion, compared by
-- each of occ's three methods ("compack", "rigid", "overlay").
--
-- Run from the occ source tree:
--   occ lua examples/lua/packing_similarity.lua

local a = occ.crystal_from_cif_file("tests/data/compack/acetic-a.cif")
local b = occ.crystal_from_cif_file("tests/data/compack/acetic-b.cif")

for _, method in ipairs({ "compack", "rigid", "overlay" }) do
  local opts = occ.PackingSimilarityOptions()
  opts.method = method
  -- safe here: P2_1/c holds both mirror images of every environment
  opts.allow_inversion = occ.has_improper_symmetry(a)
  local r = occ.compare_packing(a, b, opts)
  print(string.format("%-8s %d/%d rmsd %.4f A, inverted: %s", method,
    r.n_matched, r.n_neighbours, r.rmsd, tostring(r.inverted)))
end
