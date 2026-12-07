#pragma once
/// Relaxation of a crystal under its space group, for any LatticeCalculator.
///
/// Coordinates (after klasp's crystal_dof/strain_basis/trust_region): the
/// cell is h = (I + e) h0 with e a symmetric strain spanned by the strains
/// that every rotation of the point group leaves unchanged, so the cell keeps
/// its lattice system and the space group stays exact. In rigid mode each
/// symmetry-unique molecule has a translation and a rotation (restricted to
/// those its site symmetry allows when it sits on a special position, Z' < 1);
/// in atoms mode each symmetry-unique atom has a translation (likewise on its
/// site). Every other molecule or atom is generated from its unique one
/// through its symmetry operation at each step, and gradients are folded back
/// through the same operations, so the structure cannot leave its space group.
///
/// The optimiser is a trust-region dogleg over a Powell-damped BFGS model in
/// scaled coordinates, where every step is Bohr of displacement: rotations
/// are scaled by the molecule's radius of gyration and strains by the
/// longest cell edge. Each accepted step becomes the new reference
/// (translations from the current centres, rotations about the current
/// orientations, strain from the current cell), so the parameters stay small
/// and the angle-axis map is never near its singularity.
#include <functional>
#include <occ/crystal/lattice_calculator.h>
#include <occ/crystal/symmetryoperation.h>
#include <string>
#include <vector>

namespace occ::crystal {

class Crystal;

/// A unit cell of atoms and the symmetry it has.
struct PeriodicStructure {
  IVec atomic_numbers;
  Mat3N positions; ///< Cartesian, Bohr
  Mat3 lattice;    ///< cell vectors as columns, Bohr
  /// Atom indices of each rigid molecule; atoms in none are single-atom
  /// bodies (ions, say). Used only in rigid mode.
  std::vector<std::vector<int>> molecules;
  /// The space group's operations, in fractional coordinates. Empty: P1.
  std::vector<SymmetryOperation> symmetry;
};

/// The crystal's unit cell in occ's order: the atoms of each of
/// unit_cell_molecules() in turn, with its space group.
PeriodicStructure periodic_structure(const Crystal &crystal);

/// An orthonormal (Frobenius) basis of the symmetric strains e with
/// C e C^T = e for the Cartesian rotation C = L W L^-1 of every operation:
/// the cell deformations that keep the lattice system. Built by projecting
/// the unit strains xx, yy, zz, yz, xz, xy in turn and keeping what is new,
/// so stretches come first. P1: all six.
std::vector<Mat3> symmetric_strain_basis(
    const Mat3 &lattice, const std::vector<SymmetryOperation> &symmetry);

enum class RelaxMode {
  Rigid, ///< molecules move as rigid bodies
  Atoms, ///< every atom moves (LatticeCalculator::supports_atom_relaxation)
};

/// The symmetry-reduced coordinates of a structure, relative to a reference
/// structure (the anchor) that moves as the optimiser accepts steps.
class SymmetricCoordinates {
public:
  /// Throws if the symmetry does not map the structure onto itself (to
  /// `tolerance` Bohr) or the molecules are not whole.
  SymmetricCoordinates(const PeriodicStructure &structure, RelaxMode mode,
                       bool relax_cell, double tolerance = 2e-3);

  /// Number of free coordinates, and of each kind.
  int size() const { return m_size; }
  int num_translations() const { return m_num_translations; }
  int num_rotations() const { return m_num_rotations; }
  int num_strains() const { return static_cast<int>(m_strain_basis.size()); }
  /// Symmetry-unique bodies (molecules or atoms), and all of them.
  int num_unique() const { return static_cast<int>(m_unique.size()); }
  int num_bodies() const { return m_num_bodies; }
  const std::vector<Mat3> &strain_basis() const { return m_strain_basis; }
  /// The longest cell edge (Bohr): a strain coordinate is its amplitude
  /// times this.
  double strain_scale() const { return m_strain_scale; }

  /// The atom positions and lattice at the scaled displacement x from the
  /// anchor: x is [translations (Bohr) | rotations (rad times the
  /// molecule's radius of gyration) | strain amplitudes (times the longest
  /// cell edge)].
  void structure(const Vec &x, Mat3N &positions, Mat3 &lattice) const;

  /// dE/dx at x, from the calculator's result at structure(x).
  Vec gradient(const Vec &x, const LatticeCalculatorResult &result) const;

  /// Make structure(x) the anchor.
  void move_anchor(const Vec &x);

  /// The anchor's structure.
  const Mat3N &positions() const { return m_positions; }
  const Mat3 &lattice() const { return m_lattice; }

private:
  struct Image {
    std::vector<int> atoms; ///< structure atom of each body atom
    Mat3 rotation;          ///< Cartesian, L W L^-1
    Vec3 shift;             ///< fractional: the operation's translation + lattice
  };
  struct Body {
    Vec3 centre;  ///< anchor centre of mass, Bohr
    Mat3N offset; ///< anchor atoms minus the centre
    Mat translation_basis; ///< 3 x n, orthonormal
    Mat rotation_basis;    ///< 3 x n, orthonormal
    double radius{1.0};    ///< rotation scale, Bohr
    std::vector<Image> images; ///< the identity first
    int offset_t{0}, offset_r{0};
  };
  void apply(const Vec &x, std::vector<Vec3> &centres,
             std::vector<Mat3> &rotations, Mat3 &deformation) const;

  std::vector<Body> m_unique;
  std::vector<Mat3> m_strain_basis;
  Mat3N m_positions;
  Mat3 m_lattice;
  double m_strain_scale{1.0};
  int m_size{0}, m_num_translations{0}, m_num_rotations{0}, m_num_bodies{0};
};

struct CrystalRelaxSettings {
  RelaxMode mode{RelaxMode::Rigid};
  bool relax_cell{true};
  /// false: P1, every molecule (or atom) free; a check on whether the
  /// structure wants to break its symmetry.
  bool use_symmetry{true};
  /// External pressure, Hartree/Bohr^3: the enthalpy E + pV is minimised.
  double pressure{0.0};
  /// Converged when every scaled gradient component (Hartree/Bohr: force,
  /// torque over the radius of gyration, strain derivative over the longest
  /// cell edge) is below this.
  double gradient_tolerance{1e-5};
  /// Calculator evaluations at most.
  int max_iterations{500};
  /// Trust region (Bohr in scaled coordinates).
  double initial_radius{0.2};
  double max_radius{1.0};
  double min_radius{1e-4};
  int max_restarts{3};
  /// Relative precision of the energy: smaller changes are not evidence
  /// for or against a step.
  double energy_precision{1e-12};
  double symmetry_tolerance{2e-3}; ///< Bohr
  /// An external line-search minimiser over the scaled coordinates (fixed
  /// anchor) in place of the trust region, e.g. mults' MSTMIN or L-BFGS.
  /// Given the objective (value, and gradient into its second argument), the
  /// start, the tolerance and the evaluation budget, it returns the minimum's
  /// coordinates and whether it converged.
  using Objective = std::function<double(const Vec &, Vec &)>;
  std::function<std::pair<Vec, bool>(const Objective &, const Vec &, double,
                                     int)>
      minimizer;
  /// Called at the start and after each accepted step: step number,
  /// enthalpy (Hartree), positions (Bohr), lattice (Bohr).
  std::function<void(int, double, const Mat3N &, const Mat3 &)> on_step;
};

struct CrystalRelaxResult {
  Mat3N positions; ///< Bohr, the structure's atom order
  Mat3 lattice;    ///< Bohr
  LatticeCalculatorResult initial, final;
  double initial_enthalpy{0.0}, enthalpy{0.0}; ///< E + pV, Hartree per cell
  int iterations{0};  ///< accepted steps
  int evaluations{0}; ///< calculator calls
  bool converged{false};
  std::string termination;
  double max_gradient{0.0}; ///< scaled, Hartree/Bohr, at the end
  /// Coordinates optimised: unique bodies, translations, rotations, strains.
  int num_unique{0}, num_translations{0}, num_rotations{0}, num_strains{0};
};

/// Relax `structure` with `calculator`, which was built for it.
CrystalRelaxResult relax_crystal(LatticeCalculator &calculator,
                                 const PeriodicStructure &structure,
                                 const CrystalRelaxSettings &settings = {});

/// Second derivatives of a calculator's energy with respect to the cell's
/// strain, from central differences of its analytic gradient: Voigt
/// notation (xx, yy, zz, yz, xz, xy, engineering shear strains), per
/// volume, Hartree/Bohr^3. The cell is deformed as r -> (I + e) r, L -> (I +
/// e) L with e symmetric; in rigid mode the molecules' centres follow and
/// their orientations do not.
struct ElasticConstants {
  /// d2E/de2 / V with every body held where the strain takes it (the
  /// "raw" clamped-ion constants, without the residual stress's term)
  Mat6 clamped{Mat6::Zero()};
  /// the same with every body (all of them: a strain breaks the symmetry)
  /// relaxed to first order: clamped - H_ei H_ii^+ H_ie / V
  Mat6 relaxed{Mat6::Zero()};
  /// the residual stress, (1/V) dE/de, Voigt, Hartree/Bohr^3
  Vec6 stress{Vec6::Zero()};
  /// near-null internal modes left out of the relaxation (the crystal's
  /// overall translation: 3)
  int dropped_modes{0};
  int evaluations{0};
};

/// The elastic constants of `structure` (which should be relaxed, for the
/// relaxed constants to mean anything), by central differences of
/// `calculator`'s gradient with steps of `step` Bohr in the scaled
/// coordinates of a P1 SymmetricCoordinates: 2 (6 Z + 6) evaluations for Z
/// rigid molecules. Exact to O(step^2) for any calculator, with no second
/// derivatives of its own.
ElasticConstants elastic_constants(LatticeCalculator &calculator,
                                   const PeriodicStructure &structure,
                                   RelaxMode mode = RelaxMode::Rigid,
                                   double step = 1e-3);

/// The crystal in `reference`'s space group whose unit cell is `positions`
/// (Bohr, in periodic_structure(reference)'s order) in `lattice` (Bohr).
/// Each symmetry-unique molecule is the average of its copies taken back
/// through their symmetry operations, in fractional coordinates;
/// `max_deviation` (Bohr) gets the largest distance of any atom from its
/// symmetrised position, i.e. how far the structure has left the space group.
Crystal symmetrised_crystal(const Crystal &reference, const Mat3N &positions,
                            const Mat3 &lattice,
                            double *max_deviation = nullptr);

} // namespace occ::crystal
