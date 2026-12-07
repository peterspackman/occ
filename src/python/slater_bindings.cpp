#include "slater_bindings.h"
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <occ/core/atom.h>
#include <occ/core/element.h>
#include <occ/slater/slaterbasis.h>
#include <stdexcept>

using occ::IVec;
using occ::Mat;
using occ::Mat3N;
using occ::Vec;
using occ::Vec3;
using occ::slater::Basis;

namespace {

std::vector<occ::core::Atom> atoms_from(Eigen::Ref<const IVec> numbers,
                                        Eigen::Ref<const Mat3N> positions) {
  if (numbers.rows() != positions.cols())
    throw std::runtime_error(
        "atomic_numbers and positions must describe the same number of atoms");
  std::vector<occ::core::Atom> atoms;
  atoms.reserve(numbers.rows());
  for (Eigen::Index i = 0; i < numbers.rows(); i++)
    atoms.push_back({numbers(i), positions(0, i), positions(1, i),
                     positions(2, i)});
  return atoms;
}

Basis basis_for_symbol(const std::string &symbol, const std::string &name) {
  auto data = occ::slater::load_slaterbasis(name);
  if (!data.contains(symbol))
    throw std::runtime_error("no such slater basis for '" + symbol +
                             "' in basis set '" + name + "'");
  return data[symbol];
}

std::vector<Basis> bases_for_atomic_numbers(
    Eigen::Ref<const IVec> numbers, const std::string &name,
    const std::vector<int> &oxidation_states) {
  Mat3N dummy = Mat3N::Zero(3, numbers.rows());
  return occ::slater::slaterbasis_for_atoms(atoms_from(numbers, dummy), name,
                                            oxidation_states);
}

// Per-atom free-atom (e.g. Thakkar) densities evaluated on arbitrary points.
// Returns an (n_atoms, n_points) matrix; the promolecule density is its
// column-wise sum, and Hirshfeld/stockholder weights are rows divided by that
// sum. Uses the exact radial density (no interpolation), matching the
// convention occ::xdm uses for free-atom volumes.
Mat promolecule_atom_densities(Eigen::Ref<const IVec> numbers,
                               Eigen::Ref<const Mat3N> positions,
                               Eigen::Ref<const Mat3N> points,
                               const std::string &name,
                               const std::vector<int> &oxidation_states) {
  auto bases = occ::slater::slaterbasis_for_atoms(
      atoms_from(numbers, positions), name, oxidation_states);
  Mat result(numbers.rows(), points.cols());
  for (Eigen::Index i = 0; i < numbers.rows(); i++) {
    Vec3 origin = positions.col(i);
    Vec r = (points.colwise() - origin).colwise().norm().transpose();
    result.row(i) = bases[i].rho(r).transpose();
  }
  return result;
}

} // namespace

nb::module_ register_slater_bindings(nb::module_ &m) {
  using namespace nb::literals;

  nb::class_<Basis>(
      m, "SlaterBasis",
      "Slater-type radial density for a single free atom (e.g. Thakkar).")
      .def(nb::init<>())
      .def(
          "rho",
          [](const Basis &b, const Vec &r) -> Vec { return b.rho(r); }, "r"_a,
          "Radial density rho(r) in e/bohr^3 for an array of radii (bohr).")
      .def(
          "rho_at", [](const Basis &b, double r) -> double { return b.rho(r); },
          "r"_a, "Radial density rho(r) in e/bohr^3 at a single radius (bohr).")
      .def(
          "grad_rho",
          [](const Basis &b, const Vec &r) -> Vec { return b.grad_rho(r); },
          "r"_a, "Radial density derivative drho/dr for an array of radii.")
      .def("num_shells",
           [](const Basis &b) { return b.shells().size(); });

  m.def("slater_basis_for_symbol", &basis_for_symbol, "symbol"_a,
        "basis_name"_a = "thakkar",
        "Load the Slater basis for an element symbol (e.g. 'C', 'O-', "
        "'H_normal') from the named basis set.");

  m.def("slater_basis_for_atomic_numbers", &bases_for_atomic_numbers,
        "atomic_numbers"_a, "basis_name"_a = "thakkar",
        "oxidation_states"_a = std::vector<int>{},
        "Slater bases for a list of atomic numbers, using the same element -> "
        "basis convention as occ::xdm (neutral H maps to 'H_normal').");

  m.def("promolecule_atom_densities", &promolecule_atom_densities,
        "atomic_numbers"_a, "positions"_a, "points"_a,
        "basis_name"_a = "thakkar", "oxidation_states"_a = std::vector<int>{},
        "Per-atom free-atom densities on arbitrary points.\n\n"
        "positions: (3, n_atoms) in bohr; points: (3, n_points) in bohr.\n"
        "Returns (n_atoms, n_points) in e/bohr^3. Sum over atoms gives the\n"
        "promolecule density; row i divided by that sum is the stockholder\n"
        "weight of atom i. Uses exact radial densities (no interpolation).");

  return m;
}
