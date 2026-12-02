-- Packing similarity through the Lua bindings.
-- Run by ctest: occ lua tests/lua/packing_similarity_tests.lua <tests/data/compack>
local data_dir = assert(arg[1], "usage: packing_similarity_tests.lua <data dir>")

local function check(condition, message)
  if not condition then error(message, 2) end
end

local function crystal(name)
  return occ.crystal_from_cif_file(data_dir .. "/" .. name .. ".cif")
end

local a, b = crystal("acetic-a"), crystal("acetic-b")
check(occ.has_improper_symmetry(a), "P2_1/c has an inversion")

for _, method in ipairs({ "compack", "rigid", "overlay" }) do
  local opts = occ.PackingSimilarityOptions()
  opts.method = method
  opts.allow_inversion = true
  check(opts.method == method, "method round trip")
  local r = occ.compare_packing(a, b, opts)
  check(r.same_packing and r.n_matched == 15 and r.inverted,
    method .. ": inversion-related minima, " .. tostring(r))
  check(#r:matches() == 15, method .. ": one match per neighbour")
end

local opts = occ.PackingSimilarityOptions()
opts.method = "rigid"
opts.allow_inversion = true
local r = occ.compare_packing(crystal("acetic-carboxyl-a"), crystal("acetic-carboxyl-b"), opts)
check(r.n_matched == 1, "klasp's count for swapped carboxyls, " .. tostring(r))
print("packing similarity: ok")

-- prepared once, compared many times
local rigid = occ.PackingSimilarityOptions()
rigid.method = "rigid"
rigid.allow_inversion = true
local comparer = occ.PackingComparer(a, rigid)
local pa, pb = comparer:prepare(a), comparer:prepare(b)
check(pa.valid and pa.improper_symmetry and pa.size == 4, "prepared crystal")
local both = comparer:compare(pa, pb)
check(both.same_packing and both.inverted, "comparer, " .. tostring(both))
local proper = comparer:compare(pa, pb, false)
check(proper.same_packing and not proper.inverted, "without inversion, " .. tostring(proper))
check(both.reference_central.molecule >= 0, "central molecule image")
for _, m in ipairs(both:matches()) do
  check(m.candidate_image.molecule >= 0 and #m.candidate_image:shift() == 3, "match image")
end
print("packing comparer: ok")
