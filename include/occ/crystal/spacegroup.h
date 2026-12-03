#pragma once

#include <gemmi/symmetry.hpp>
#include <map>
#include <occ/crystal/hkl.h>
#include <occ/crystal/symmetryoperation.h>
#include <occ/crystal/unitcell.h>
#include <string>
#include <tuple>
#include <vector>

namespace occ::crystal {

using occ::IVec;
using occ::Mat3N;

using SGData = gemmi::SpaceGroup;

class ReciprocalAsymmetricUnit {
public:
  ReciprocalAsymmetricUnit(const SGData *sg) : m_asu(sg) {}
  bool is_in(const HKL &hkl) const {
    return m_asu.is_in({hkl.h, hkl.k, hkl.l});
  }

private:
  gemmi::ReciprocalAsu m_asu;
};

/**
 * This class represents a space group.
 *
 * A space group describes the symmetries within a crystal structure
 * of a crystal structure. Provides methods for accessing and
 * manipulating space group data.
 */
class SpaceGroup {
public:
  /**
   * Constructs a space group with only translational symmetry.
   */
  SpaceGroup();

  /**
   * Constructs a space group with the given space group number.
   *
   * \param num The space group number.
   *
   * \throws std::invalid_argument if the given number is not a valid space
   * group number.
   */
  SpaceGroup(int num);

  /**
   * \brief Constructs a space group with the given space symbol.
   *
   * \param symbol The space group symbol.
   *
   * \throws std::invalid_argument if the given space group can't be found
   */
  SpaceGroup(const std::string &symbol);

  /**
   * \brief Constructs a space group with the list of symmetry operations
   * in their string form, if the list of symops is not a known space group,
   * it will still construct the object and may be used (even though it is not
   * necessarily valid)
   *
   * \param symops The space group symmetry operations
   */
  SpaceGroup(const std::vector<std::string> &symops);

  /**
   * \brief Constructs a space group with the list of symmetry operations.
   * if the list of symops is not a known space group,
   * it will still construct the object and may be used (even though it is not
   * necessarily valid)
   *
   * \param symops The space group symmetry operations
   */
  SpaceGroup(const std::vector<SymmetryOperation> &symops);

  /**
   * \brief Returns the space group number of this space group.
   * \return The space group number.
   */
  int number() const;

  /**
   * \brief Returns the Hermann-Mauguin (international tables) symbol for this
   * object
   * \return The space group symbol.
   */
  const std::string &symbol() const;

  /**
   * \brief Returns the Hermann-Mauguin (international tables) symbol for this
   * object, shortened e.g P 1 2 1 -> P2
   * \return The space group name.
   */
  const std::string &short_name() const;

  /**
   * \brief Returns the list of symmetry operations for this space group.
   *
   * \return The list of symmetry operations.
   */
  const std::vector<SymmetryOperation> &symmetry_operations() const;

  /**
   * \brief Determine whether this space group has the choice between
   * hexagonal (H) and rhombohedral (R) settings.
   *
   * \return true if there's a choice to be made, false otherwise
   */
  bool has_H_R_choice() const;

  /**
   * \brief Apply all symmetry operations to a provided set of fractional
   * coordinates, with the identity symop always first
   *
   * \return a pair of `IVec`, `Mat3N` corresponding to the integer
   * representation `SymmetryOperation::to_int` of the symop applied to each
   * point, and the points after that symop application. If N points were
   * provided and this SpaceGroup has 8 symmetry operations, then the
   * resulting `IVec` will have dimension (N*8,) and the `Mat3N` of
   * coordinates will have dimension (3, N*8).
   */
  /**
   * \brief Whether this space group is in the standard (ITA reference) setting.
   *
   * Space groups have many settings -- P2_1/c, P2_1/a and P2_1/n are all space
   * group 14 -- and tabulated data (subgroup relations, Wyckoff positions) is
   * given for the standard one. Structures in the wild often are not.
   *
   * \note For the 24 groups with two origin choices (Pnnn, Fddd, ...) the
   * standard setting is origin choice 2, whereas `SpaceGroup(number)` gives
   * origin choice 1. Use `standard_setting()` to get the former.
   */
  bool is_standard_setting() const;

  /**
   * \brief This space group in its standard (ITA reference) setting.
   */
  SpaceGroup standard_setting() const;

  /**
   * \brief The change of basis taking this setting to the standard one.
   *
   * Returns \f$(P, p)\f$ such that \f$x_{std} = P^{-1}(x - p)\f$, i.e. the same
   * convention used for subgroup transformations. The identity when this space
   * group is already in the standard setting.
   */
  std::pair<Mat3, Vec3> standard_setting_transform() const;

  std::pair<IVec, Mat3N> apply_all_symmetry_operations(const Mat3N &) const;

  std::pair<IVec, Mat3N> apply_rotations(const Mat3N &) const;

  inline auto reciprocal_asu() const {
    return ReciprocalAsymmetricUnit(m_sgdata);
  }

  /**
   * \brief The distinct rotations acting on reciprocal space, as integer
   * matrices.
   *
   * A reflection h maps under (R|t) to (R^T)^-1 h, and the group is closed
   * under inversion, so the orbit of h is its orbit under {R^T}. Friedel's law
   * adds -R^T, giving the Laue group. Translations do not enter: they change
   * the phase of F(h), not its magnitude, so reflections related by these
   * rotations share an intensity.
   */
  std::vector<Eigen::Matrix3i> laue_rotations() const;

private:
  void update_from_sgdata();
  int m_number{0};
  std::string m_symbol{"XX"};
  std::string m_short_name{"unknown"};
  const SGData *m_sgdata{nullptr};
  std::vector<SymmetryOperation> m_symops;
};

/// How far the cell is from having the group's symmetry: the largest change
/// any operation makes to the metric tensor, relative to its largest
/// element. Zero (to rounding) for a consistent cell; a tetragonal group on a
/// cell with a != b, say, gives roughly |a - b| / a.
double cell_symmetry_mismatch(const SpaceGroup &group, const UnitCell &cell);

/// Logs a warning naming `what` when the cell does not have the group's
/// symmetry (beyond `tolerance`, relative): the operations will then build
/// molecules that do not hold together. Returns whether it fits.
bool check_cell_symmetry(const SpaceGroup &group, const UnitCell &cell,
                         const std::string &what, double tolerance = 1e-3);

} // namespace occ::crystal
