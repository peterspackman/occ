#pragma once
/// "model0": a rigid DES-XFF model derived from ONE monomer wavefunction,
/// with nothing fitted to dimer or crystal energies.
///
/// Every per-atom parameter comes from the monomer's ISA atoms (occ::dma::build_stockholder_atoms)
/// and its XDM exchange-hole moments and polarisabilities (occ::xdm):
///
///  ES  charge, and ranks 1-3 from the ISA atoms' aspherical shape channels;
///      a nucleus plus one exponential cloud (q_c, w) fitted to the spherical
///      atom's own potential over the contact range.
///  EX  monopole and width from the ISA atom's density self-overlap,
///      S_aa(R)^p = q_x^2 exp(-R / w_x) over the wall's overlap window, and
///      ranks 1-3 so that the set reproduces the density's anisotropic wall
///      shift on a sphere; scaled by a universal amplitude.
///  DS  monopole and width from the XDM self C6 and C8.
///  IND isotropic XDM polarisabilities; the static set is the ES set with the
///      cloud charge as its monopole; the bond charges reproduce the ISA
///      charges.
///  DATM (optional) from the XDM polarisabilities and C6.
///
/// This is the derived-only model scored on X23 (ranks 3 and 3, kappa_sp =
/// 0.10671). The universal constants it needs are in Model0Constants, with
/// where each came from.
#include <cmath>
#include <occ/core/molecule.h>
#include <occ/desxff/model.h>
#include <occ/qm/wavefunction.h>
#include <string>

namespace occ::desxff {

struct Model0Constants {
  /// The exchange sets' global scale: k_x = 6.6313, fitted with p and
  /// kappa_sp to frozen-monomer first-order exchange energies of dimers
  /// alone (def2-SVPD), times exp(-0.517) from a fit of only
  /// the global constants (with a6 and a8) to dimer interaction energies.
  /// Each atom's set is scaled by its square root.
  double exchange_scale{6.6313 * std::exp(-0.517)};
  /// The overlap power in S_aa^p, fitted with k_x.
  double p{0.9781};
  /// sp-hybridised atoms' extra exchange, fitted with k_x to the same
  /// first-order exchange energies.
  double kappa_sp{0.10671};
  /// The dispersion kernel's a6 and a8, fitted with exchange_scale.
  double a6{1.032}, a8{1.076};
  /// Overlap window S_aa in which the exchange monopole and width are fitted:
  /// the overlaps of atoms at van der Waals contact, where the exchange wall
  /// matters.
  double overlap_window_low{5e-4}, overlap_window_high{5e-2};
  /// Range of the cloud's fit to the atom's own potential, Bohr: the short
  /// range where its penetration matters, less the core nearest the nucleus.
  double es_fit_low{0.6}, es_fit_high{4.0};
  /// 0: induced dipole widths are the ES widths, as in the paper, which keeps
  /// the dipoles finite with SI Eq. 16's restraint alone. > 0 raises each to
  /// cbrt(alpha / (48 margin)), below which a pair of equal dipoles at
  /// contact polarises without bound (a guard needed by flexible models).
  double dipole_width_margin{0.0};
  /// DATM width as a multiple of the dispersion width, and the DATM cutoff
  /// (Bohr, 10 Angstrom), as in the X23 scoring of the derived model.
  double datm_width_scale{1.1};
  double datm_cutoff{kDefaultCutoff};
};

struct Model0Settings {
  Model0Constants constants{};
  /// The monomer SCF the constants were fitted at.
  std::string method{"wb97x"}, basis{"def2-svpd"};
  /// Highest rank kept in the ES (and static) and EX sets.
  int es_rank{3}, ex_rank{3};
  /// Add three-body dispersion (the derived-only X23 model is better without).
  bool datm{false};
  /// The ISA build: Lebedev points per radial shell and radial samples of
  /// the pro-atoms.
  int lebedev_points{110};
  int num_radial_sample{400};
  /// ISA convergence: largest charge change in the last Newton step (e).
  double isa_charge_tolerance{1e-4};
};

/// Every intermediate of the derivation, per atom, for checking.
struct Model0Atoms {
  Vec q, q_cloud, w_es; ///< ISA charge; ES cloud charge and width
  Vec q_ex, w_ex;       ///< exchange monopole (before scaling) and width
  Vec q_ds, w_ds;       ///< dispersion monopole and width
  Vec polarizability;   ///< XDM, Bohr^3
  std::vector<Set> es;  ///< ranks 0-3, reference (wavefunction) axes
  std::vector<Set> ex;  ///< ranks 0-3 before the amplitude, same axes
  Vec ex_scale;         ///< (1 + kappa_sp sp) sqrt(exchange_scale)
  std::vector<bool> sp;
};

/// Throws unless `mol` (with its charge and multiplicity) is a closed-shell
/// singlet, which model0 needs: check before running its SCF.
void require_closed_shell(const occ::core::Molecule &mol);

/// The molecule template derived from `wfn`, a converged closed-shell SCF
/// at settings.method / settings.basis, of a neutral molecule or an ion. Atom
/// order and the reference geometry are the wavefunction's.
///
/// The ISA charges of buried atoms follow density noise the SCF energy
/// cannot see: urea's C moves by 1e-2 e between densities converged to the
/// default 1e-5 commutator, so converge the SCF to 1e-8.
MoleculeTemplate derive_model0(const qm::Wavefunction &wfn,
                               const Model0Settings &settings = {},
                               Model0Atoms *intermediates = nullptr);

/// The model of one template per wavefunction, with the model-wide
/// constants of model0.
Model model0(const std::vector<qm::Wavefunction> &wfns,
             const Model0Settings &settings = {},
             std::vector<Model0Atoms> *intermediates = nullptr);

} // namespace occ::desxff
