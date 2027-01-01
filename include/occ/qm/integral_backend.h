#pragma once
#include <memory>
#include <occ/core/linear_algebra.h>
#include <occ/gto/shell.h>
#include <occ/qm/cint_interface.h>
#include <occ/qm/mo.h>
#include <optional>
#include <string>
#include <utility>
#include <vector>

/// Integral libraries other than the built-in kernels.
///
/// `IntegralEngine`, `IntegralEngineDF` and `SemiNumericalExchange` decide what
/// is computed; a backend may compute it. An engine asks for a backend for its
/// basis when it is constructed, and offers it each build: a method that
/// returns nothing leaves the work to the built-in kernels, so a backend only
/// implements what it is good at. Failures throw.
///
/// Backends see matrices, never orbitals or spin: everything is linear or
/// quadratic in plain symmetric density matrices P, with
///   J[P](m,n) = sum P(k,l) (mn|kl),   K[P](m,n) = sum P(k,l) (mk|nl).
/// `SpinDensities` translates between these and the scaled, stacked matrices
/// used elsewhere.
namespace occ::qm {

using MatList = std::vector<Mat>;

struct JKMatrices {
  MatList J, K; ///< one per density; empty if not requested
};

/// The two-electron operator, 1/r or for omega > 0 erf(omega r)/r, and the
/// integral contributions that may be neglected.
struct TwoElectronOperator {
  double omega{0.0};
  double precision{1e-12};
};

/// Energy c_j (P|P) + c_k sum_s (P_s P_s|exchange) of a total density P and
/// densities P_s, whose derivatives a backend returns.
struct JKEnergy {
  const Mat &total;
  const MatList &spin;
  double c_j{0.0}, c_k{0.0};
};

/// Whether single precision is enough for responses in equations that are to be
/// solved to this tolerance: it changes them by about 1e-7 relative to their
/// largest elements.
inline bool single_precision_response(double tolerance) {
  return tolerance >= 1e-6;
}

/// Density fitting in one auxiliary basis.
class FittedBackend {
public:
  struct Options {
    TwoElectronOperator op;
    /// Added to the metric's diagonal, relative to its largest element.
    double metric_ridge{0.0};
    enum class Store { Choose, Direct, Stored } store{Store::Choose};
    size_t max_store_bytes{0}; ///< for Store::Choose
    /// How well equations with the responses are to be solved.
    double response_tolerance{0.0};
  };

  virtual ~FittedBackend() = default;
  /// J[P] for each density.
  virtual std::optional<MatList> coulomb(const MatList &P,
                                         const Options &) const {
    return std::nullopt;
  }
  /// K[C C^T] for each set of occupied orbitals.
  virtual std::optional<MatList> exchange(const MatList &C,
                                          const Options &) const {
    return std::nullopt;
  }
  /// K[P] of the response densities P = X C^T + C X^T of occupied orbitals C,
  /// for each X; or, `on_orbitals`, K[P] C.
  virtual std::optional<MatList>
  exchange_response(const Mat &C, const MatList &X, bool on_orbitals,
                    const Options &) const {
    return std::nullopt;
  }
  /// Whether that takes less time than with four-centre integrals, screened
  /// for small changes.
  virtual bool has_fast_exchange_response() const { return false; }
  /// Derivatives of 1/2 (P|P) and, for orbitals, of
  /// c_k sum_s tr(P_s K[P_s]), P_s = C_s C_s^T, at fixed P. The derivative
  /// matrices are dJ[P]/dR and dK[C C^T]/dR for each nuclear coordinate.
  virtual std::optional<Mat3N> coulomb_gradient(const Mat &P,
                                                const Options &) const {
    return std::nullopt;
  }
  virtual std::optional<Mat> coulomb_hessian(const Mat &P,
                                             const Options &) const {
    return std::nullopt;
  }
  virtual std::optional<MatList> coulomb_derivatives(const Mat &P,
                                                     const Options &) const {
    return std::nullopt;
  }
  virtual std::optional<Mat3N> exchange_gradient(const MatList &C, double c_k,
                                                 const Options &) const {
    return std::nullopt;
  }
  virtual std::optional<Mat> exchange_hessian(const MatList &C, double c_k,
                                              const Options &) const {
    return std::nullopt;
  }
  virtual std::optional<MatList> exchange_derivatives(const Mat &C,
                                                      const Options &) const {
    return std::nullopt;
  }
};

/// Whether a change of the density matrix, by its largest element, since the
/// last full build is a small `change` for an IntegralBackend. Single precision
/// adds errors of up to about 1e-6 of it: nothing that matters for the first
/// limit, and far less than the density still changes from build to build for
/// the second.
inline bool is_small_change(double since_full, double since_last) {
  return since_full < 1e-4 || since_full < 100 * since_last;
}

/// Integrals over one orbital basis, which the backend keeps a copy of.
class IntegralBackend {
public:
  using Op = cint::Operator;
  virtual ~IntegralBackend() = default;

  /// Density fitting of this basis in `aux`; null if unsupported.
  virtual std::unique_ptr<FittedBackend>
  fitted(const gto::AOBasis &aux) const {
    return nullptr;
  }

  /// Overlap, kinetic, nuclear attraction (effective charges) or two-centre
  /// Coulomb matrix; `omega` is for the last.
  virtual std::optional<Mat> one_electron(Op, double omega) const {
    return std::nullopt;
  }
  /// Derivatives of tr(P (T + V)) - tr(W S) at fixed P and W, without ECPs.
  virtual std::optional<Mat3N> one_electron_gradient(const Mat &P,
                                                     const Mat &W) const {
    return std::nullopt;
  }
  virtual std::optional<Mat> one_electron_hessian(const Mat &P,
                                                  const Mat &W) const {
    return std::nullopt;
  }
  /// dS/dR and d(T + V)/dR for each nuclear coordinate.
  virtual std::optional<std::pair<MatList, MatList>>
  one_electron_derivatives() const {
    return std::nullopt;
  }

  virtual std::optional<Mat> ecp() const { return std::nullopt; }
  virtual std::optional<Mat3N> ecp_gradient(const Mat &P) const {
    return std::nullopt;
  }
  virtual std::optional<Mat> ecp_hessian(const Mat &P) const {
    return std::nullopt;
  }
  virtual std::optional<MatList> ecp_derivatives() const {
    return std::nullopt;
  }

  virtual std::optional<JKMatrices>
  coulomb_exchange(const MatList &P, bool coulomb, bool exchange,
                   const TwoElectronOperator &) const {
    return std::nullopt;
  }
  virtual std::optional<Mat3N> jk_gradient(const JKEnergy &,
                                           const TwoElectronOperator &) const {
    return std::nullopt;
  }
  virtual std::optional<Mat> jk_hessian(const JKEnergy &,
                                        const TwoElectronOperator &) const {
    return std::nullopt;
  }
  /// dJ[P]/dR and dK[P]/dR for each nuclear coordinate.
  virtual std::optional<JKMatrices>
  jk_derivatives(const Mat &P, bool coulomb, bool exchange,
                 const TwoElectronOperator &) const {
    return std::nullopt;
  }

  /// Seminumerical K[P] on a grid, with overlap fitting. Less accurate ways
  /// may be used for a small `change` of P, and as the tolerance allows if it
  /// is for equations that are to be solved to `response_tolerance`.
  virtual std::optional<MatList>
  seminumerical_exchange(const Mat3N &points, const Vec &weights,
                         const MatList &P, const TwoElectronOperator &,
                         bool change, double response_tolerance) const {
    return std::nullopt;
  }

  /// Derivatives of sum_s tr(P_s K[P_s]) for the above at fixed P_s: with
  /// respect to the atoms, where points move with their atom at fixed weights,
  /// and with respect to the weight of each point.
  struct SeminumericalGradient {
    Mat3N atoms;
    Vec weights;
  };
  virtual std::optional<SeminumericalGradient>
  seminumerical_exchange_gradient(const Mat3N &points, const Vec &weights,
                                  const std::vector<int> &point_atoms,
                                  const MatList &P,
                                  const TwoElectronOperator &) const {
    return std::nullopt;
  }

  /// Points that move with atoms, those of an atom after each other, and the
  /// derivatives (points x 3N) of the logarithms of their weights.
  struct PointsOfAtoms {
    const Mat3N &points;
    const Vec &weights;
    const std::vector<int> &atoms;
    const Mat &weight_changes;
  };
  /// Derivatives of the energy sum_g w e for orbitals C, Q and N, with
  /// e = (C C^T x) . A (C Q^T x) - (N^T x) . (Q^T x) for the functions x at a
  /// point and the potentials A of their pairs: second ones, without those of
  /// the weights, and e of each point. And for each coordinate those of K[D] =
  /// sum_g w x (A D x)^T side by side: (K[C Q^T] + K[C Q^T]^T) C / 2, where
  /// dQ/dX are columns of Q_changes, K[C C^T] C and K[C C^T]^T Q. Single
  /// precision may be used.
  struct SeminumericalMoving {
    Mat hessian;
    Vec energies;
    MatList matrices;
  };
  virtual std::optional<SeminumericalMoving>
  seminumerical_exchange_moving(const PointsOfAtoms &, const Mat &C,
                                const Mat &Q, const Mat &N,
                                const Mat &Q_changes,
                                const TwoElectronOperator &) const {
    return std::nullopt;
  }
  /// For each coordinate, the derivative of sum_g w x x^T times Y.
  virtual std::optional<MatList> grid_overlap_moving(const PointsOfAtoms &,
                                                     const Mat &Y) const {
    return std::nullopt;
  }

  /// For density functionals of derivative order 0 (LDA), 1 (GGA) or 2
  /// (meta-GGA), on points where neighbours follow each other: the density of
  /// P, then its gradient, then the kinetic energy density, by columns; and
  /// the potential matrix for the factors of dft::potential_factors. Both are
  /// linear, and for a small `change` of P or the factors less accurate ways
  /// may be used. Functions are negligible below `threshold`.
  virtual std::optional<Mat> grid_density(const Mat3N &points, const Mat &P,
                                          int order, double threshold,
                                          bool change) const {
    return std::nullopt;
  }
  virtual std::optional<Mat> grid_potential(const Mat3N &points,
                                            const Mat &factors,
                                            double threshold,
                                            bool change) const {
    return std::nullopt;
  }

  /// The changes of the potential matrices for the densities P1, where those
  /// of `nspin` spins follow each other. `kernel` has a matrix for each
  /// point in its columns [i + m * j], with m = nspin * {1, 4, 5}[order],
  /// which gives the changes of the factors of all spins from those of the
  /// densities, in the order of grid_density. They are for equations that are
  /// to be solved to `tolerance`.
  virtual std::optional<std::vector<Mat>>
  grid_response(const Mat3N &points, const Mat &kernel, int order, int nspin,
                const std::vector<Mat> &P1, double threshold,
                double tolerance) const {
    return std::nullopt;
  }

  /// Derivatives for moving atoms at fixed occupied orbitals, from points that
  /// move with one of them: of the potential matrices times the orbitals, for
  /// each coordinate of an atom, or with `hessian` second ones of the energy,
  /// without those of the weights. `factors` are those of grid_potential with
  /// the spins after each other, `kernel` as in grid_response, and `weights`
  /// has the derivatives of the logarithms of the weights. C has the orbitals
  /// of all spins, n_occ of each. Single precision may be used.
  struct MovingPoints {
    const Mat3N &points;
    int atom, order;
    const Mat &factors, &kernel, &weights;
  };
  struct MovingGrid {
    std::vector<Mat> potentials;
    Mat hessian;
  };
  virtual std::optional<MovingGrid>
  grid_moving(const MovingPoints &points, const Mat &C,
              const std::vector<size_t> &n_occ, double threshold,
              bool hessian) const {
    return std::nullopt;
  }

  /// Derivatives of the energy of a functional for the above density and
  /// factors, at fixed P and weights, with respect to the positions of each
  /// function and each point. If the `points_move` with their atoms, which both
  /// are then added to, less accurate ways may be used whose errors cancel.
  struct GridGradient {
    Mat3N functions, points;
  };
  virtual std::optional<GridGradient> grid_gradient(const Mat3N &points,
                                                    const Mat &factors,
                                                    const Mat &P,
                                                    double threshold,
                                                    bool points_move) const {
    return std::nullopt;
  }
};

/// The densities of restricted or unrestricted orbitals as backends take them,
/// and their results in the form the engines return: J of the total density
/// and K of each spin's, where restricted orbitals have the single "spin"
/// D = C C^T, and unrestricted matrices are alpha rows over beta rows.
class SpinDensities {
public:
  /// Nothing for general spinorbitals, whose K has off-diagonal spin blocks.
  static std::optional<SpinDensities> from(const MolecularOrbitals &mo);

  const Mat &total() const { return m_total; }
  const MatList &spin() const { return m_spin; }
  /// The energy jf * E_J + kf * E_K of IntegralEngine::jk_gradient.
  JKEnergy energy(double jf, double kf) const {
    return {m_total, m_spin, 0.5 * jf, restricted() ? -kf : -0.5 * kf};
  }
  /// J[total], from J of each of `spin()`.
  Mat total_coulomb(const MatList &J) const;
  /// One matrix for both spins.
  Mat both(const Mat &J) const;
  /// One matrix per spin.
  Mat stacked(const MatList &K) const;

  /// C_s with C_s C_s^T the densities of `spin()`, without empty columns.
  static MatList occupied(const MolecularOrbitals &mo);

private:
  bool restricted() const { return m_spin.size() == 1; }
  Mat m_total;
  MatList m_spin;
};

enum class IntegralLibrary {
  Libcint,  ///< the built-in kernels alone
  Emint,    ///< emint on the CPU
  EmintGPU, ///< emint, with two-electron matrices and gradients on the GPU
};

/// The library of engines constructed from now on. At first it is the one
/// named by the OCC_INTEGRALS environment variable, or libcint.
IntegralLibrary integral_library();
/// Throws if this build of occ, or this computer, does not support it.
void set_integral_library(IntegralLibrary);
/// "libcint", "emint" or "emint-gpu"; throws on anything else.
IntegralLibrary integral_library_from_name(const std::string &name);
std::string integral_library_name(IntegralLibrary);

/// A backend of the current library for a basis, or null for libcint.
std::unique_ptr<IntegralBackend>
make_integral_backend(const gto::AOBasis &basis);

} // namespace occ::qm
