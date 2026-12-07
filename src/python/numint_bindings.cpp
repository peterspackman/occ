#include "numint_bindings.h"
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <occ/numint/grid_settings.h>
#include <occ/numint/molecular_grid.h>

using occ::IVec;
using occ::Mat3N;
using occ::Vec;
using occ::numint::AtomGrid;
using occ::numint::GridQuality;
using occ::numint::GridSettings;
using occ::numint::MolecularGrid;

namespace {

// Becke-partitioned integration grid for a bare geometry (no basis set needed).
// Returns concatenated points (3, N) in bohr and weights (N) that already
// include the Becke partition factor, so summing f(r_i) * w_i over all points
// integrates f over the whole molecule.
std::pair<Mat3N, Vec> becke_grid(Eigen::Ref<const Mat3N> positions,
                                 Eigen::Ref<const IVec> atomic_numbers,
                                 const GridSettings &settings) {
  MolecularGrid grid(positions, atomic_numbers, settings);
  std::vector<AtomGrid> atom_grids;
  atom_grids.reserve(grid.n_atoms());
  Eigen::Index total = 0;
  for (size_t i = 0; i < grid.n_atoms(); i++) {
    atom_grids.push_back(grid.get_partitioned_atom_grid(i));
    total += atom_grids.back().points.cols();
  }

  Mat3N points(3, total);
  Vec weights(total);
  Eigen::Index offset = 0;
  for (const auto &ag : atom_grids) {
    const Eigen::Index n = ag.points.cols();
    points.block(0, offset, 3, n) = ag.points;
    weights.segment(offset, n) = ag.weights;
    offset += n;
  }
  return {points, weights};
}

GridSettings settings_for_quality(const std::string &quality) {
  if (quality == "coarse")
    return GridSettings::from_grid_quality(GridQuality::Coarse);
  if (quality == "standard")
    return GridSettings::from_grid_quality(GridQuality::Standard);
  if (quality == "fine")
    return GridSettings::from_grid_quality(GridQuality::Fine);
  if (quality == "veryfine")
    return GridSettings::from_grid_quality(GridQuality::VeryFine);
  throw std::runtime_error("unknown grid quality '" + quality +
                           "' (expected coarse/standard/fine/veryfine)");
}

} // namespace

nb::module_ register_numint_bindings(nb::module_ &m) {
  using namespace nb::literals;

  m.def("grid_settings_for_quality", &settings_for_quality, "quality"_a,
        "GridSettings for a named quality: coarse, standard, fine, veryfine.");

  m.def("becke_grid", &becke_grid, "positions"_a, "atomic_numbers"_a,
        "settings"_a,
        "Becke-partitioned molecular integration grid from geometry alone.\n\n"
        "positions: (3, n_atoms) in bohr. Returns (points (3, N) in bohr,\n"
        "weights (N)) with the Becke partition already folded into the\n"
        "weights, so sum(f(points) * weights) integrates f over the molecule.");

  return m;
}
