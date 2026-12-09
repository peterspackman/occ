#include <occ/qm/io/orca_json.h>
#include <nlohmann/json.hpp>
#include <fstream>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fmt/core.h>
#include <fmt/ostream.h>
#include <occ/core/element.h>
#include <occ/core/gensqrtinv.h>
#include <occ/core/log.h>
#include <occ/core/timings.h>
#include <occ/gto/density.h>
#include <occ/qm/hf.h>
#include <occ/qm/io/conversion.h>
#include <occ/qm/io/fchkreader.h>
#include <occ/qm/io/fchkwriter.h>
#include <occ/qm/io/moldenreader.h>
#include <occ/qm/io/moldenwriter.h>
#include <occ/qm/io/wavefunction_json.h>
#include <occ/qm/merge.h>
#include <occ/qm/opmatrix.h>
#include <occ/qm/orb.h>
#include <occ/qm/partitioning.h>
#include <occ/qm/spinorbital.h>
#include <occ/qm/wavefunction.h>

namespace fs = std::filesystem;

namespace occ::qm {

using occ::io::FchkReader;
using occ::qm::merge_atoms;
using occ::qm::merge_basis_sets;
using occ::qm::merge_molecular_orbitals;

Wavefunction::Wavefunction(const FchkReader &fchk)
    : num_electrons(fchk.num_electrons()), basis(fchk.basis_set()),
      nbf(basis.nbf()), atoms(fchk.atoms()) {
  energy.total = fchk.scf_energy();
  // Effective nuclear charges without ECP blocks: a valence-only
  // wavefunction (GFN2-xTB); its core electrons are those charges' deficit.
  const auto zeff = fchk.nuclear_charges();
  if (!basis.have_ecps() && zeff.size() == static_cast<Eigen::Index>(atoms.size())) {
    std::vector<int> core(atoms.size(), 0);
    bool any = false;
    for (size_t i = 0; i < atoms.size(); i++) {
      core[i] = static_cast<int>(std::lround(atoms[i].atomic_number - zeff(i)));
      any = any || core[i] != 0;
    }
    if (any)
      basis.set_ecp_electrons(core);
  }
  set_molecular_orbitals(fchk);
  compute_density_matrix();
  // A natural-orbital fchk (a correlated density, fractional occupations)
  // carries its density only in "Total SCF Density": rebuilt from the MOs with
  // integer occupations it would be the wrong one, so prefer the stored density
  if (mo.kind == SpinorbitalKind::Restricted && fchk.has_scf_density()) {
    namespace conv = occ::io::conversion::orb;
    auto rows = [&](const Mat &m) {
      return basis.is_pure() ? conv::from_gaussian_order_spherical(basis, m)
                             : conv::from_gaussian_order_cartesian(basis, m);
    };
    const Mat stored =
        rows(rows(fchk.scf_density_matrix()).transpose()).transpose();
    if ((stored - mo.D).cwiseAbs().maxCoeff() > 1e-6) {
      occ::log::info("Using the density stored in the fchk file: it differs "
                     "from the occupied orbitals' (natural orbitals?)");
      mo.D = stored;
    }
  }
}

Wavefunction::Wavefunction(const OrcaJSONReader &json)
    : num_electrons(json.num_electrons()), basis(json.basis_set()),
      nbf(basis.nbf()), atoms(json.atoms()) {
  energy.total = json.scf_energy();
  size_t rows, cols;

  mo.kind = json.spinorbital_kind();
  mo.n_alpha = json.num_alpha();
  mo.n_beta = json.num_beta();
  mo.n_ao = nbf;

  if (mo.kind == SpinorbitalKind::General) {
    throw std::runtime_error(
        "Reading MOs from Orca json unsupported for General spinorbitals");
  } else if (mo.kind == SpinorbitalKind::Unrestricted) {
    std::tie(rows, cols) =
        occ::qm::matrix_dimensions<SpinorbitalKind::Unrestricted>(nbf);
    mo.C = Mat(rows, cols);
    mo.energies = Vec(rows);
    block::a(mo.C) = json.alpha_mo_coefficients();
    block::b(mo.C) = json.beta_mo_coefficients();
    block::a(mo.energies) = json.alpha_mo_energies();
    block::b(mo.energies) = json.beta_mo_energies();
  } else {
    mo.C = json.alpha_mo_coefficients();
    mo.energies = json.alpha_mo_energies();
  }
  mo.update_occupied_orbitals();
  compute_density_matrix();
}

Wavefunction::Wavefunction(const MoldenReader &molden)
    : num_electrons(molden.num_electrons()), basis(molden.basis_set()),
      nbf(molden.nbf()), atoms(molden.atoms()) {
  // the reader has already converted coefficients to occ's AO convention
  nbf = basis.nbf();
  mo.kind = molden.spinorbital_kind();
  mo.n_alpha = molden.num_alpha();
  mo.n_beta = molden.num_beta();
  mo.n_ao = nbf;

  if (mo.kind == SpinorbitalKind::Unrestricted) {
    auto [rows, cols] =
        occ::qm::matrix_dimensions<SpinorbitalKind::Unrestricted>(nbf);
    mo.C = Mat(rows, cols);
    mo.energies = Vec(rows);
    mo.occupation = Vec(rows);
    block::a(mo.C) = molden.alpha_mo_coefficients();
    block::b(mo.C) = molden.beta_mo_coefficients();
    block::a(mo.energies) = molden.alpha_mo_energies();
    block::b(mo.energies) = molden.beta_mo_energies();
    block::a(mo.occupation) = molden.alpha_occupations();
    block::b(mo.occupation) = molden.beta_occupations();
  } else {
    mo.C = molden.alpha_mo_coefficients();
    mo.energies = molden.alpha_mo_energies();
    mo.occupation = 0.5 * molden.alpha_occupations();
  }
  mo.update_occupied_orbitals_fractional();
  compute_density_matrix();
}

Wavefunction::Wavefunction(const Wavefunction &wfn_a, const Wavefunction &wfn_b)
    : num_electrons(wfn_a.num_electrons + wfn_b.num_electrons),
      basis(merge_basis_sets(wfn_a.basis, wfn_b.basis)), nbf(basis.nbf()),
      atoms(merge_atoms(wfn_a.atoms, wfn_b.atoms)) {

  mo = MolecularOrbitals(wfn_a.mo, wfn_b.mo);
  mo.update_occupied_orbitals();

  if (wfn_a.have_xdm_parameters && wfn_b.have_xdm_parameters) {
    occ::log::debug("Merging XDM parameters");
    have_xdm_parameters = true;
    occ::log::debug("Merging XDM polarizabilities");
    xdm_polarizabilities = Vec(wfn_a.xdm_polarizabilities.rows() +
                               wfn_b.xdm_polarizabilities.rows());
    xdm_polarizabilities << wfn_a.xdm_polarizabilities,
        wfn_b.xdm_polarizabilities;

    occ::log::debug("Merging XDM moments");
    xdm_moments = Mat(wfn_a.xdm_moments.rows(),
                      wfn_a.xdm_moments.cols() + wfn_b.xdm_moments.cols());
    xdm_moments.leftCols(wfn_a.xdm_moments.cols()) = wfn_a.xdm_moments;
    xdm_moments.rightCols(wfn_b.xdm_moments.cols()) = wfn_b.xdm_moments;

    occ::log::debug("Merging XDM volumes");
    xdm_volumes = Vec(wfn_a.xdm_volumes.rows() + wfn_b.xdm_volumes.rows());
    xdm_volumes << wfn_a.xdm_volumes, wfn_b.xdm_volumes;
    occ::log::debug("Merging XDM free volumes");
    xdm_free_volumes =
        Vec(wfn_a.xdm_free_volumes.rows() + wfn_b.xdm_free_volumes.rows());
    xdm_free_volumes << wfn_a.xdm_free_volumes, wfn_b.xdm_free_volumes;
    occ::log::debug("Finished merging");
  }
}

void Wavefunction::set_molecular_orbitals(const FchkReader &fchk) {
  size_t rows, cols;
  nbf = basis.nbf();
  mo.kind = fchk.spinorbital_kind();
  mo.n_alpha = fchk.num_alpha();
  mo.n_beta = fchk.num_beta();
  mo.n_ao = nbf;
  if (mo.kind == SpinorbitalKind::General) {
    throw std::runtime_error(
        "Reading MOs from g09 unsupported for General spinorbitals");
  } else if (mo.kind == SpinorbitalKind::Unrestricted) {
    std::tie(rows, cols) =
        occ::qm::matrix_dimensions<SpinorbitalKind::Unrestricted>(nbf);
    mo.C = Mat(rows, cols);
    mo.energies = Vec(rows);
    block::a(mo.C) = fchk.alpha_mo_coefficients();
    block::b(mo.C) = fchk.beta_mo_coefficients();
    block::a(mo.energies) = fchk.alpha_mo_energies();
    block::b(mo.energies) = fchk.beta_mo_energies();
  } else {
    mo.C = fchk.alpha_mo_coefficients();
    mo.energies = fchk.alpha_mo_energies();
  }
  mo = occ::io::conversion::orb::from_gaussian_order(basis, mo);
  mo.update_occupied_orbitals();
}

void Wavefunction::compute_density_matrix() { mo.update_density_matrix(); }

void Wavefunction::symmetric_orthonormalize_molecular_orbitals(
    const Mat &overlap) {
  mo = mo.symmetrically_orthonormalized(overlap);
  // TODO remove this and make sure it's all performed in the mo method
  mo.update_occupied_orbitals();
}

void Wavefunction::apply_transformation(const occ::Mat3 &rot,
                                        const occ::Vec3 &trans) {
  apply_rotation(rot);
  apply_translation(trans);
}
void Wavefunction::apply_translation(const occ::Vec3 &trans) {
  basis.translate(trans);
  occ::core::translate_atoms(atoms, trans);
}

void Wavefunction::apply_rotation(const occ::Mat3 &rot) {
  // check if identity matrix, otherwise do the rotation and
  // update the orbitals
  if (!rot.isIdentity(1e-6)) {
    mo.rotate(basis, rot);
    basis.rotate(rot);
    occ::core::rotate_atoms(atoms, rot);
    mo.update_occupied_orbitals();
    compute_density_matrix();
  } else {
    occ::log::debug("Skipping rotation by identity matrix");
  }
}

occ::Mat3N Wavefunction::positions() const {
  occ::Mat3N pos(3, atoms.size());
  for (size_t i = 0; i < atoms.size(); i++) {
    pos(0, i) = atoms[i].x;
    pos(1, i) = atoms[i].y;
    pos(2, i) = atoms[i].z;
  }
  return pos;
}

occ::IVec Wavefunction::atomic_numbers() const {
  occ::IVec nums(atoms.size());
  for (size_t i = 0; i < atoms.size(); i++) {
    nums(i) = atoms[i].atomic_number;
  }
  return nums;
}

void Wavefunction::save(FchkWriter &fchk) {
  bool have_ecps = basis.have_ecps();
  occ::timing::start(occ::timing::category::io);
  fchk.set_scalar("Number of atoms", atoms.size());
  fchk.set_scalar("Charge", charge());
  fchk.set_scalar("Multiplicity", multiplicity());
  fchk.set_scalar("SCF Energy", energy.total);
  fchk.set_scalar("Number of electrons", num_electrons);
  fchk.set_scalar("Number of alpha electrons", std::max(mo.n_alpha, mo.n_beta));
  fchk.set_scalar("Number of beta electrons", std::min(mo.n_alpha, mo.n_beta));
  fchk.set_scalar("Number of basis functions", nbf);
  fchk.set_scalar("Number of independent functions", nbf);
  fchk.set_scalar("Number of point charges in /Mol/", 0);
  fchk.set_scalar("Number of translation vectors", 0);
  fchk.set_scalar("Force Field", 0);

  // nuclear charges
  occ::IVec nums = atomic_numbers();
  occ::Vec atomic_prop = nuclear_charges(nums);
  fchk.set_vector("Atomic numbers", nums);
  fchk.set_vector("Nuclear charges", atomic_prop);
  fchk.set_vector("Current cartesian coordinates", positions());
  fchk.set_vector("Int Atom Types", occ::IVec::Zero(nums.rows()));
  fchk.set_vector("MM Charges", occ::Vec::Zero(nums.rows()));
  fchk.set_vector("Atom residue num", occ::IVec::Zero(nums.rows()));

  // atomic weights
  for (Eigen::Index i = 0; i < atomic_prop.rows(); i++)
    atomic_prop(i) = static_cast<double>(occ::core::Element(nums(i)).mass());
  fchk.set_vector("Integer atomic weights",
                  atomic_prop.array().round().cast<int>());
  fchk.set_vector("Real atomic weights", atomic_prop);

  if (mo.kind == SpinorbitalKind::General) {
    throw std::runtime_error(
        "Writing general spinorbital wavefunctions to fchk is not supported");
  }

  // Rebuild the density in Gaussian AO order from the MOs and their actual
  // occupations, so fractional occupations (e.g. natural orbitals) survive
  auto mo_fchk = occ::io::conversion::orb::to_gaussian_order(basis, mo);
  if (mo_fchk.occupation.size() == mo_fchk.C.rows()) {
    mo_fchk.update_occupied_orbitals_fractional();
  } else {
    mo_fchk.update_occupied_orbitals();
  }
  mo_fchk.update_density_matrix();
  const Mat &Dfchk = mo_fchk.D;

  std::vector<double> density_lower_triangle, spin_density_lower_triangle;
  density_lower_triangle.reserve(nbf * (nbf + 1) / 2);

  if (mo.kind == SpinorbitalKind::Unrestricted) {
    // Gaussian expects n_alpha >= n_beta, occ puts the extra electron in beta
    const bool swap_spins = mo.n_beta > mo.n_alpha;
    auto Ca = swap_spins ? block::b(mo_fchk.C) : block::a(mo_fchk.C);
    auto Cb = swap_spins ? block::a(mo_fchk.C) : block::b(mo_fchk.C);
    auto ea =
        swap_spins ? block::b(mo_fchk.energies) : block::a(mo_fchk.energies);
    auto eb =
        swap_spins ? block::a(mo_fchk.energies) : block::b(mo_fchk.energies);
    auto da = swap_spins ? block::b(Dfchk) : block::a(Dfchk);
    auto db = swap_spins ? block::a(Dfchk) : block::b(Dfchk);
    fchk.set_vector("Alpha Orbital Energies", ea);
    fchk.set_vector("Alpha MO coefficients", Ca);
    fchk.set_vector("Beta Orbital Energies", eb);
    fchk.set_vector("Beta MO coefficients", Cb);

    spin_density_lower_triangle.reserve(nbf * (nbf + 1) / 2);
    for (Eigen::Index row = 0; row < nbf; row++) {
      for (Eigen::Index col = 0; col <= row; col++) {
        // occ's unrestricted density blocks carry a factor of 1/2
        double va = da(row, col) * 2, vb = db(row, col) * 2;
        density_lower_triangle.push_back(va + vb);
        // Gaussian's spin density is alpha - beta
        spin_density_lower_triangle.push_back(va - vb);
      }
    }
  } else {
    fchk.set_vector("Alpha Orbital Energies", mo_fchk.energies);
    fchk.set_vector("Alpha MO coefficients", mo_fchk.C);
    for (Eigen::Index row = 0; row < nbf; row++) {
      for (Eigen::Index col = 0; col <= row; col++) {
        density_lower_triangle.push_back(Dfchk(row, col) * 2);
      }
    }
  }
  fchk.set_vector("Total SCF Density", density_lower_triangle);
  if (spin_density_lower_triangle.size() > 0)
    fchk.set_vector("Spin SCF Density", spin_density_lower_triangle);
  fchk.set_method(method);
  fchk.set_basis_name(basis.name());
  fchk.set_basis(basis);

  std::vector<int> shell2atom;
  shell2atom.reserve(basis.size());
  for (const auto &x : basis.shell_to_atom()) {
    shell2atom.push_back(x + 1);
  }
  fchk.set_vector("Shell to atom map", shell2atom);

  if (have_ecps) {
    // Gaussian's layout (see FchkReader::ecp_shells): per atom, 10 channel
    // slots stored column-major (natom x 10) as 1-based primitive ranges.
    // Slot 0 is the local channel (l = LMax), slot k > 0 has l = k - 1.
    const size_t natom = atoms.size();
    std::vector<int> ecp_lmax(natom, 0), ecp_lpskip(natom, 1);
    const auto &ecp_shell2atom = basis.ecp_shell_to_atom();
    for (size_t s = 0; s < basis.ecp_shells().size(); s++) {
      size_t a = ecp_shell2atom[s];
      ecp_lmax[a] =
          std::max(ecp_lmax[a], static_cast<int>(basis.ecp_shells()[s].l));
      ecp_lpskip[a] = 0;
    }
    std::vector<int> ecp_kfirst(10 * natom, 0), ecp_klast(10 * natom, 0);
    std::vector<int> ecp_nlp;
    std::vector<double> ecp_clp1, ecp_zlp;
    for (size_t a = 0; a < natom; a++) {
      if (ecp_lpskip[a] != 0)
        continue;
      for (int slot = 0; slot <= ecp_lmax[a]; slot++) {
        const int l = slot == 0 ? ecp_lmax[a] : slot - 1;
        if (slot > 0 && l == ecp_lmax[a])
          continue;
        const int first = static_cast<int>(ecp_nlp.size()) + 1;
        for (size_t s = 0; s < basis.ecp_shells().size(); s++) {
          const auto &sh = basis.ecp_shells()[s];
          if (ecp_shell2atom[s] != a || static_cast<int>(sh.l) != l)
            continue;
          for (size_t i = 0; i < sh.num_primitives(); i++) {
            ecp_nlp.push_back(sh.ecp_r_exponents(i));
            ecp_zlp.push_back(sh.exponents(i));
            ecp_clp1.push_back(sh.contraction_coefficients(i, 0));
          }
        }
        if (static_cast<int>(ecp_nlp.size()) >= first) {
          ecp_kfirst[a + natom * slot] = first;
          ecp_klast[a + natom * slot] = static_cast<int>(ecp_nlp.size());
        }
      }
    }
    // array dimensions Gaussian writes alongside the ECP data
    fchk.set_scalar("ECP-MxAtEC", 250000);
    fchk.set_scalar("ECP-MaxLECP", 10);
    fchk.set_scalar("ECP-MaxAtL", 2250000);
    fchk.set_scalar("ECP-MxTECP", 11250000);
    fchk.set_scalar("ECP-LenNCZ", ecp_nlp.size());
    fchk.set_vector("ECP-KFirst", ecp_kfirst);
    fchk.set_vector("ECP-KLast", ecp_klast);
    fchk.set_vector("ECP-LMax", ecp_lmax);
    fchk.set_vector("ECP-LPSkip", ecp_lpskip);
    fchk.set_vector<int, double>("ECP-RNFroz", basis.ecp_electrons());
    fchk.set_vector("ECP-NLP", ecp_nlp);
    fchk.set_vector("ECP-CLP1", ecp_clp1);
    fchk.set_vector("ECP-CLP2", std::vector<double>(ecp_nlp.size(), 0.0));
    fchk.set_vector("ECP-ZLP", ecp_zlp);
  }

  // virial ratio -V/T; the kinetic energy is unknown for loaded wavefunctions
  if (energy.kinetic != 0.0) {
    fchk.set_scalar("Virial ratio",
                    -(energy.total - energy.kinetic) / energy.kinetic);
  }

  occ::timing::stop(occ::timing::category::io);
}

Vec Wavefunction::electric_potential(const Mat3N &points) const {
  if (have_xtb_data)
    return xtb_electric_potential(points);
  HartreeFock hf(basis);
  Vec esp_e = hf.electronic_electric_potential_contribution(mo, points);
  Vec esp_n = hf.nuclear_electric_potential_contribution(points);
  return esp_e + esp_n;
}

Vec Wavefunction::xtb_electric_potential(const Mat3N &points) const {
  if (!have_xtb_data)
    throw std::runtime_error(
        "xtb_electric_potential: wavefunction has no xTB atomic charges");
  const bool multipoles = xtb_atomic_dipoles.cols() == atoms.size();
  const bool damped = xtb_multipole_radii.size() == atoms.size();
  const auto [k3, k5] = xtb_multipole_damping_exponents;
  Vec result = Vec::Zero(points.cols());
  for (size_t a = 0; a < atoms.size(); a++) {
    const Vec3 pos(atoms[a].x, atoms[a].y, atoms[a].z);
    const Mat3N r = points.colwise() - pos;
    const Vec r2 = r.colwise().squaredNorm();
    const Vec inv_r = r2.array().rsqrt();
    const Vec inv_r3 = inv_r.array().cube();
    result.array() += xtb_atomic_charges(a) * inv_r.array();
    if (!multipoles)
      continue;
    // GFN2's AES damping, as its reaction field applies it at cavity points
    // (occ::scrf::multipole_kernel): CAMM moments are partitioned density,
    // and the bare kernels overshoot close to the atom. r₀ is the atom's own
    // radius; a point probe has none to average with.
    Eigen::ArrayXd f3 = Eigen::ArrayXd::Ones(points.cols()), f5 = f3;
    if (damped) {
      const Eigen::ArrayXd ratio = xtb_multipole_radii(a) * inv_r.array();
      f3 = 1.0 / (1.0 + 6.0 * ratio.pow(k3));
      f5 = 1.0 / (1.0 + 6.0 * ratio.pow(k5));
    }
    result.array() +=
        (xtb_atomic_dipoles.col(a).transpose() * r).transpose().array() *
        inv_r3.array() * f3;
    // Θ_kl r_k r_l / r⁵ with Θ in [xx, xy, yy, xz, yz, zz] order
    const auto &q = xtb_atomic_quadrupoles.col(a);
    const auto x = r.row(0).array(), y = r.row(1).array(),
               z = r.row(2).array();
    const Eigen::ArrayXd theta_rr =
        q(0) * x * x + q(2) * y * y + q(5) * z * z +
        2.0 * (q(1) * x * y + q(3) * x * z + q(4) * y * z);
    result.array() +=
        theta_rr * inv_r3.array() * inv_r.array().square() * f5;
  }
  return result;
}

Mat3N Wavefunction::electric_field(const Mat3N &points) const {
  HartreeFock hf(basis);
  Mat3N efield_e = hf.electronic_electric_field_contribution(mo, points);
  Mat3N efield_n = hf.nuclear_electric_field_contribution(points);
  return efield_e + efield_n;
}

Mat Wavefunction::overlap_matrix() const {
  HartreeFock hf(basis);
  return hf.compute_overlap_matrix();
}

Vec Wavefunction::mulliken_charges() const {

  HartreeFock hf(basis);
  Mat overlap = hf.compute_overlap_matrix();

  Vec charges = -2 * occ::qm::mulliken_partition(basis, mo, overlap);

  const auto &ecp_electrons = basis.ecp_electrons();
  for (size_t i = 0; i < atoms.size(); i++) {
    charges(i) += atoms[i].atomic_number - ecp_electrons[i];
  }
  return charges;
}

Vec Wavefunction::lowdin_charges() const {
  Eigen::SelfAdjointEigenSolver<Mat> solver(overlap_matrix());
  const Mat sqrt_s = solver.eigenvectors() *
                     solver.eigenvalues().cwiseSqrt().asDiagonal() *
                     solver.eigenvectors().transpose();
  const Vec pop = (sqrt_s * mo.total_density_matrix() * sqrt_s).diagonal();

  const auto bf_to_atom = basis.bf_to_atom();
  const auto &ecp_electrons = basis.ecp_electrons();
  Vec charges(atoms.size());
  for (size_t i = 0; i < atoms.size(); i++)
    charges(i) = atoms[i].atomic_number - ecp_electrons[i];
  for (Eigen::Index u = 0; u < pop.size(); u++)
    charges(bf_to_atom[u]) -= pop(u);
  return charges;
}

Mat Wavefunction::mayer_bond_orders() const {
  // Per-spin densities with electron-count normalisation: occ's D is half
  // the spin density when unrestricted, and the α density when restricted.
  std::vector<Mat> spin_densities;
  switch (mo.kind) {
  case SpinorbitalKind::Restricted:
    spin_densities = {mo.D, mo.D};
    break;
  case SpinorbitalKind::Unrestricted:
    spin_densities = {2 * block::a(mo.D), 2 * block::b(mo.D)};
    break;
  default:
    throw std::runtime_error(
        "Mayer bond orders are not implemented for general spinorbitals");
  }

  const Mat S = overlap_matrix();
  const auto bf_to_atom = basis.bf_to_atom();
  Mat bond_orders = Mat::Zero(atoms.size(), atoms.size());
  for (const auto &P : spin_densities) {
    const Mat PS = P * S;
    const Mat products = PS.cwiseProduct(PS.transpose());
    for (Eigen::Index u = 0; u < products.rows(); u++)
      for (Eigen::Index v = 0; v < products.cols(); v++)
        bond_orders(bf_to_atom[u], bf_to_atom[v]) += 2 * products(u, v);
  }
  bond_orders.diagonal().setZero();
  return bond_orders;
}

Vec Wavefunction::electron_density(const Mat3N &pos, SpinComponent spin) const {
  // evaluate_density_on_grid owns the R/U/G dispatch (and throws for general).
  // Restricted -> total density (length N); unrestricted -> [rho_a; rho_b] (2N).
  Mat rho = occ::density::evaluate_density_on_grid<0>(*this, pos);

  if (mo.kind == SpinorbitalKind::Unrestricted) {
    switch (spin) {
    case SpinComponent::Alpha:
      return block::a(rho);
    case SpinComponent::Beta:
      return block::b(rho);
    default:
      return block::a(rho) + block::b(rho);
    }
  }
  // Restricted: alpha and beta are each half of the total density.
  if (spin != SpinComponent::Total)
    rho *= 0.5;
  return rho;
}

Mat3N Wavefunction::electron_density_gradient(const Mat3N &pos) const {
  return occ::density::evaluate_density_on_grid<1>(*this, pos)
      .rightCols(3)
      .transpose();
}

Vec Wavefunction::electron_density_mo(const Mat3N &pos, int mo_index) const {
  constexpr auto R = SpinorbitalKind::Restricted;

  switch (mo.kind) {
  case R: {
    auto D = mo.density_matrix_single_mo(mo_index);
    return occ::density::evaluate_density_on_grid<0, R>(basis, D, pos);
  }
  default:
    throw std::runtime_error("Only restricted case for mo density implemented");
  }
}

Vec Wavefunction::mo_amplitude(const Mat3N &pos, int mo_index,
                               SpinComponent spin) const {
  auto evaluate = [&](const auto &C) {
    if (mo_index < 0 || mo_index >= C.cols())
      throw std::runtime_error(fmt::format("Invalid MO index {} (have {} MOs)",
                                           mo_index, C.cols()));
    return occ::density::evaluate_orbitals_on_grid(basis, C.col(mo_index), pos);
  };
  switch (mo.kind) {
  case SpinorbitalKind::Restricted:
    return evaluate(mo.C);
  case SpinorbitalKind::Unrestricted:
    if (spin == SpinComponent::Total)
      throw std::runtime_error("MO amplitudes of an unrestricted wavefunction "
                               "need a spin: alpha or beta");
    return spin == SpinComponent::Alpha ? evaluate(block::a(mo.C))
                                        : evaluate(block::b(mo.C));
  default:
    throw std::runtime_error(
        "MO amplitudes are not implemented for general spinorbitals");
  }
}

Mat3N Wavefunction::electron_density_mo_gradient(const Mat3N &pos,
                                                 int mo_index) const {
  constexpr auto R = SpinorbitalKind::Restricted;

  switch (mo.kind) {
  case R: {
    auto D = mo.density_matrix_single_mo(mo_index);
    return occ::density::evaluate_density_on_grid<1, R>(basis, D, pos)
        .rightCols(3)
        .transpose();
  }
  default:
    throw std::runtime_error("Only restricted case for mo density implemented");
  }
}

namespace {
// lower-cased extension; ".molden.input" (ORCA) counts as ".molden"
std::string wavefunction_extension(const std::string &filename) {
  std::string name = fs::path(filename).filename().string();
  std::transform(name.begin(), name.end(), name.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (name.size() > 13 && name.ends_with(".molden.input"))
    return ".molden";
  return fs::path(name).extension().string();
}

// ORCA's JSON output (orca_2json): a Molecule object, not occ's own layout
bool is_orca_json(const std::string &filename) {
  std::ifstream in(filename);
  const auto doc = nlohmann::json::parse(in, nullptr, false);
  return !doc.is_discarded() && doc.is_object() && doc.contains("Molecule") &&
         !doc.contains("electrons");
}

bool is_fchk_extension(const std::string &ext) {
  return ext == ".fchk" || ext == ".fch";
}
} // namespace

Wavefunction Wavefunction::load(const std::string &filename) {
  std::string ext = wavefunction_extension(filename);
  if (is_fchk_extension(ext)) {
    FchkReader reader(filename);
    return Wavefunction(reader);
  } else if (ext == ".molden") {
    MoldenReader reader(filename);
    return Wavefunction(reader);
  } else if (ext == ".json" && is_orca_json(filename)) {
    return Wavefunction(occ::io::OrcaJSONReader(filename));
  } else if (io::valid_json_format_string(ext)) {
    io::JsonFormat fmt = io::json_format(ext);
    io::JsonWavefunctionReader reader(filename, fmt);
    return reader.wavefunction();
  } else
    throw std::runtime_error(fmt::format(
        "Unknown wavefunction format: '{}', could not read in", ext));
}

bool Wavefunction::is_likely_wavefunction_filename(
    const std::string &filename) {
  std::string ext = wavefunction_extension(filename);
  return is_fchk_extension(ext) || ext == ".molden" ||
         io::valid_json_format_string(ext);
}

bool Wavefunction::save(const std::string &filename) {
  std::string ext = wavefunction_extension(filename);
  if (io::valid_json_format_string(ext)) {
    occ::io::JsonWavefunctionWriter json_writer;
    json_writer.set_format(ext);
    json_writer.write(*this, filename);
  } else if (is_fchk_extension(ext)) {
    occ::io::FchkWriter fchk_writer(filename);
    save(fchk_writer);
    fchk_writer.write();
  } else if (ext == ".molden") {
    occ::io::write_molden(*this, filename);
  } else {
    occ::log::warn("Unknown wavefunction format: '{}', skipping writing", ext);
    return false;
  }
  occ::log::info("wavefunction stored in {}", filename);
  return true;
}

} // namespace occ::qm
