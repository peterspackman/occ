#pragma once
#include <occ/numint/molecular_grid.h>
#include <occ/qm/mo.h>
#include <occ/gto/shell.h>
#include <occ/slater/slaterbasis.h>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace occ::xdm {

/**
 * @brief Pro-atom radial densities defining the stockholder partition.
 *
 * XDM's default partition is classic Hirshfeld: weights from the Thakkar
 * free-atom promolecule. Supplying converged pro-atoms here (occ::dma's ISA
 * weight functions, say) switches the partition **without touching the
 * free-atom reference volumes**, which stay Thakkar because V_free is by
 * definition a property of the free atom -- alpha scales as
 * alpha_free * (V / V_free), so changing the denominator would silently
 * rescale every polarizability and every C6.
 */
struct ProAtomDensities {
  Vec radii;                  ///< strictly increasing radial grid, bohr
  std::vector<Vec> densities; ///< one per atom, each the length of `radii`

  inline bool empty() const { return densities.empty(); }

  /// rho_j(|r|) for a block of radii: linear between grid points, with an
  /// exponential tail beyond the last one. A hard zero out there would leave
  /// the stockholder weights as 0/0 wherever every atom has run off its grid.
  Vec rho(size_t atom, const Vec &r) const;
};

struct XDMAtomList {
  const std::vector<occ::core::Atom> &atoms;
  const Vec &polarizabilities;
  const Mat &moments;
  const Vec &volume;
  const Vec &volume_free;
};

class XDM {
public:
  struct Parameters {
    double a1{0.7};
    double a2{1.4}; // angstroms
  };

  XDM(const occ::gto::AOBasis &basis, int charge = 0,
      const Parameters &params = {0.7, 1.4});

  double energy(const occ::qm::MolecularOrbitals &mo);

  const Mat3N &forces(const occ::qm::MolecularOrbitals &mo);

  inline const auto &moments() const { return m_moments; }
  /// Anisotropic counterparts, (6, n_atoms) as xx, yy, zz, xy, xz, yz: the
  /// <M1^2> exchange-hole dipole tensor (each grid point's hole dipole lies
  /// along the direction from the nucleus, so its outer product replaces the
  /// squared length) and the Hirshfeld r^3 volume tensor. Their traces are
  /// moments().row(0) and atom_volume(); the traceless parts carry the atom's
  /// dispersion and polarisability anisotropy.
  inline const auto &moment_tensors() const { return m_moment_tensors; }
  inline const auto &volume_tensors() const { return m_volume_tensors; }
  inline const auto &hirshfeld_charges() const { return m_hirshfeld_charges; }
  inline const auto &atom_volume() const { return m_volume; }
  inline const auto &free_atom_volume() const { return m_volume_free; }

  inline const auto &polarizabilities() const { return m_polarizabilities; }

  inline const auto &parameters() const { return m_params; }

  /// Partition the density with these pro-atoms instead of the Thakkar free
  /// atoms. Must be set before energy(); an empty set restores the default.
  ///
  /// Passing occ::dma's Hirshfeld-partition pro-atoms is a no-op by
  /// construction (they *are* the Thakkar free atoms), which is the regression
  /// test for this path.
  void set_proatom_densities(ProAtomDensities p) { m_proatoms = std::move(p); }
  inline const ProAtomDensities &proatom_densities() const { return m_proatoms; }

private:
  void populate_moments(const occ::qm::MolecularOrbitals &mo);
  template <occ::qm::SpinorbitalKind spinorbital_kind>
  void populate_moments_impl(const occ::qm::MolecularOrbitals &mo);
  void populate_polarizabilities();

  occ::gto::AOBasis m_basis;
  occ::numint::MolecularGrid m_grid;
  std::vector<occ::numint::AtomGrid> m_atom_grids;
  std::vector<occ::slater::Basis> m_slater_basis;
  Mat m_density_matrix;
  Mat m_moments;
  Mat m_moment_tensors;
  Mat m_volume_tensors;
  Vec m_volume;
  Vec m_polarizabilities;
  Vec m_volume_free;
  Vec m_hirshfeld_charges;
  double m_energy{0.0};
  Mat3N m_forces;
  bool m_atomic_ion{false};
  int m_charge{0};
  Parameters m_params{};
  ProAtomDensities m_proatoms{};
};

std::pair<double, Mat3N>
xdm_dispersion_energy(const XDMAtomList &atom_info,
                      const XDM::Parameters &params = {});

std::tuple<double, Mat3N, Mat3N>
xdm_dispersion_interaction_energy(const XDMAtomList &atom_info_a,
                                  const XDMAtomList &atom_info_b,
                                  const XDM::Parameters &params = {});

/**
 * @brief Compute the XDM dispersion energy and nuclear gradient for a
 * wavefunction.
 *
 * Self-contained entry point intended to be injected into
 * occ::qm::GradientEvaluator as a dispersion callback, so that occ_qm does not
 * depend on occ_xdm. If @p params is empty, functional-specific parameters are
 * looked up (falling back to a1=0.7, a2=1.4).
 */
std::pair<double, Mat3N>
xdm_dispersion_gradient(const occ::gto::AOBasis &basis,
                        const occ::qm::MolecularOrbitals &mo, int charge,
                        const std::string &functional,
                        const std::optional<XDM::Parameters> &params = std::nullopt);

} // namespace occ::xdm
