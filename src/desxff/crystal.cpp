#include <fmt/core.h>
#include <occ/core/units.h>
#include <occ/crystal/symmetryoperation.h>
#include <occ/desxff/crystal.h>
#include <stdexcept>

namespace occ::desxff {

namespace {

/// Bohr: how far a template's interatomic distances may be from the crystal
/// molecule's -- a template from another source's geometry of the same
/// molecule passes, two swapped atoms do not.
constexpr double kTemplateTolerance = 0.02;

/// Angstrom: how far an atom may sit from where a symmetry operation puts it.
constexpr double kPlacementTolerance = 1e-2;

/// Max |d_ab - d'_ab| over the two geometries' interatomic distances.
double distance_mismatch(const Mat3N &x, const Mat3N &y) {
  double worst = 0.0;
  for (int a = 0; a < x.cols(); ++a)
    for (int b = a + 1; b < x.cols(); ++b)
      worst = std::max(worst, std::abs((x.col(a) - x.col(b)).norm() -
                                       (y.col(a) - y.col(b)).norm()));
  return worst;
}

} // namespace

// Crystal geometries come from occ, so they take occ's Angstrom-to-Bohr, not
// the extended-XYZ files' (kExtxyzAngstromToBohr).
UnitCell unit_cell(const Model &model, const occ::crystal::Crystal &crystal) {
  const auto &unique = crystal.symmetry_unique_molecules();
  if (model.molecules.size() != unique.size())
    throw std::invalid_argument(fmt::format(
        "DES-XFF: the model has {} molecule template(s), the crystal {} "
        "symmetry-unique molecule(s)",
        model.molecules.size(), unique.size()));
  for (size_t u = 0; u < unique.size(); ++u) {
    const auto &t = model.molecules[u];
    const auto Z = unique[u].atomic_numbers();
    bool same = Z.size() == t.size();
    for (int a = 0; same && a < t.size(); ++a)
      same = Z(a) == t.atomic_numbers[a];
    if (same)
      same = distance_mismatch(unique[u].positions() *
                                   occ::units::ANGSTROM_TO_BOHR,
                               t.reference) < kTemplateTolerance;
    if (!same)
      throw std::invalid_argument(fmt::format(
          "DES-XFF: template {} ('{}') is not symmetry-unique molecule {} "
          "with its atoms in occ's order",
          u, t.name, u));
  }

  UnitCell cell;
  cell.lattice = crystal.unit_cell().direct() * occ::units::ANGSTROM_TO_BOHR;
  for (const auto &m : crystal.unit_cell_molecules()) {
    // the symmetry-unique molecule's atoms through the symmetry operation,
    // each matched to one atom of this molecule; an improper operation
    // places the template's mirror image
    const int u = m.asymmetric_molecule_idx();
    const Mat3N ref = unique[u].positions();
    const Mat3N pos = m.positions();
    const auto [rot, trans] = m.asymmetric_unit_transformation();
    PlacedMolecule pm;
    pm.template_index = u;
    pm.mirrored = rot.determinant() < 0;
    pm.positions = Mat3N(3, ref.cols());
    std::vector<bool> used(pos.cols(), false);
    for (int a = 0; a < ref.cols(); ++a) {
      const Vec3 target = rot * ref.col(a) + trans;
      int match = -1;
      for (int b = 0; b < pos.cols(); ++b)
        if (!used[b] &&
            m.atomic_numbers()(b) == unique[u].atomic_numbers()(a) &&
            (match < 0 ||
             (pos.col(b) - target).norm() < (pos.col(match) - target).norm()))
          match = b;
      if (match < 0 || (pos.col(match) - target).norm() > kPlacementTolerance)
        throw std::runtime_error(fmt::format(
            "DES-XFF: cannot place unit cell molecule {} on its template",
            m.unit_cell_molecule_idx()));
      used[match] = true;
      pm.positions.col(a) = pos.col(match) * occ::units::ANGSTROM_TO_BOHR;
    }
    cell.molecules.push_back(std::move(pm));
  }
  return cell;
}

} // namespace occ::desxff
