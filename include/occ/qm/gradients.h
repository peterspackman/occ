#pragma once
#include <occ/core/atom.h>
#include <occ/core/element.h>
#include <occ/core/log.h>
#include <occ/core/timings.h>
#include <occ/qm/expectation.h>
#include <occ/qm/mo.h>
#include <functional>
#include <string>
#include <optional>

namespace occ::qm {

enum class DispersionType {
  None,
  D4
};

/// Callback that computes a dispersion energy and nuclear gradient for the
/// given basis / orbitals / charge. Used to inject corrections (e.g. XDM) that
/// live in libraries above occ_qm, so occ_qm need not depend on them.
using DispersionGradientFunc = std::function<std::pair<double, Mat3N>(
    const AOBasis &, const MolecularOrbitals &, int)>;

namespace impl {

// Helper to compute D4 dispersion energy and gradient
std::pair<double, Mat3N> compute_d4_dispersion(
    const std::vector<core::Atom> &atoms,
    int charge,
    const std::string &functional);

inline double accumulate2(SpinorbitalKind sk, int r, Mat op, Mat D) {
  double result = 0.0;
  switch (sk) {
  case SpinorbitalKind::Unrestricted: {
    result += 4 * block::a(op).row(r).dot(block::a(D).row(r));
    result += 4 * block::b(op).row(r).dot(block::b(D).row(r));
    break;
  }
  case SpinorbitalKind::General: {
    // every spin block, as the unrestricted case: rows r and nbf + r hold
    // the aa/ba and ab/bb blocks of basis function r
    const int nbf = D.rows() / 2;
    result += 4 * op.row(r).dot(D.row(r));
    result += 4 * op.row(nbf + r).dot(D.row(nbf + r));
    break;
  }
  default: {
    result += 4 * op.row(r).dot(D.row(r));
    break;
  }
  }
  return result;
}

} // namespace impl

template <typename Proc> class GradientEvaluator {

public:
  explicit GradientEvaluator(Proc &p)
      : m_proc(p), m_gradients(Mat3N::Zero(3, p.atoms().size())), m_schwarz_computed(false) {}

  /**
   * @brief Enable D4 dispersion correction
   * @param functional DFT functional name for D4 parameters (e.g., "pbe", "b3lyp")
   */
  inline void set_dispersion_d4(const std::string &functional) {
    m_dispersion_type = DispersionType::D4;
    m_dispersion_functional = functional;
  }

  /**
   * @brief Supply an external dispersion-gradient correction (e.g. XDM).
   *
   * The callback is invoked with (basis, mo, charge) and returns
   * {energy, gradient}. Kept generic so corrections defined in libraries above
   * occ_qm can be injected without occ_qm depending on them.
   */
  inline void set_dispersion_callback(DispersionGradientFunc callback) {
    m_dispersion_callback = std::move(callback);
  }

  inline Mat3N nuclear_repulsion() const {
    Mat3N result = m_proc.nuclear_repulsion_gradient();
    return result;
  }

  inline Mat3N electronic(const MolecularOrbitals &mo) {
    // Compute Schwarz matrix once and cache it
    if (!m_schwarz_computed) {
      occ::log::debug("Computing Schwarz screening matrix for gradients");
      m_schwarz = m_proc.compute_schwarz_ints();
      m_schwarz_computed = true;
    }
    
    occ::log::info("computing atomic gradients");

    Mat3N result = m_proc.additional_atomic_gradients(mo);
    result += m_proc.compute_one_electron_gradient(mo);
    // Two-electron part, contracted inside the integral loop (no derivative
    // Fock matrices).
    result += m_proc.two_electron_gradient(mo, m_schwarz);
    // mo.D is half the total density
    result += 2.0 * m_proc.compute_ecp_gradient(mo);
    return result;
  }

  inline const Mat3N &operator()(const MolecularOrbitals &mo) {

    occ::timing::start(occ::timing::gradient);

    m_gradients = nuclear_repulsion();
    m_gradients += electronic(mo);

    // Add dispersion gradient if enabled
    if (m_dispersion_type == DispersionType::D4 &&
        m_dispersion_functional.has_value()) {
      const auto &basis = m_proc.aobasis();
      int charge = basis.effective_nuclear_charge() -
                   static_cast<int>(mo.num_electrons());
      occ::log::debug("Computing D4 dispersion gradient");
      const auto &atoms = m_proc.atoms();
      auto [e_disp, grad_disp] =
          impl::compute_d4_dispersion(atoms, charge, m_dispersion_functional.value());
      occ::log::info("D4 dispersion energy: {:20.12f} Ha", e_disp);
      m_gradients += grad_disp;
    }

    // External dispersion correction (e.g. XDM) injected by the caller.
    if (m_dispersion_callback) {
      const auto &basis = m_proc.aobasis();
      int charge = basis.effective_nuclear_charge() -
                   static_cast<int>(mo.num_electrons());
      occ::log::debug("Computing external dispersion gradient");
      auto [e_disp, grad_disp] = m_dispersion_callback(basis, mo, charge);
      occ::log::info("Dispersion energy: {:20.12f} Ha", e_disp);
      m_gradients += grad_disp;
    }

    occ::timing::stop(occ::timing::gradient);

    // Log Cartesian gradients with atom labels
    const auto &atoms = m_proc.atoms();
    for (int atom = 0; atom < m_gradients.cols(); atom++) {
      occ::log::info("{:2s}{:3d}: {:12.8f} {:12.8f} {:12.8f}",
                     core::Element(atoms[atom].atomic_number).symbol(), atom,
                     m_gradients(0, atom), m_gradients(1, atom),
                     m_gradients(2, atom));
    }
    return m_gradients;
  }

private:
  Proc &m_proc;
  Mat3N m_gradients;
  mutable Mat m_schwarz;
  mutable bool m_schwarz_computed;
  DispersionType m_dispersion_type{DispersionType::None};
  std::optional<std::string> m_dispersion_functional;
  DispersionGradientFunc m_dispersion_callback;
};

} // namespace occ::qm
