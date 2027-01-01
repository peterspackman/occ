// Integrals from emint (https://github.com/peterspackman/emint), through its C
// interface.
#include "emint_backend.h"
#include <array>
#include <cstdint>
#include <emint.h>
#include <limits>
#include <mutex>
#include <occ/core/constants.h>
#include <occ/core/log.h>
#include <occ/core/parallel.h>
#include <stdexcept>

namespace occ::qm::emint {

namespace {

// Highest angular momenta with tested derivatives: orbital and fitting bases.
constexpr int max_orbital_l = 4, max_fitting_l = 6;

[[noreturn]] void fail(const char *what) {
  const char *message = emint_last_error();
  throw std::runtime_error(std::string("emint: ") + what + ": " +
                           (message ? message : "unknown error"));
}

void check(int32_t status, const char *what) {
  if (status != 0)
    fail(what);
}

template <auto destroy> struct Deleter {
  template <typename T> void operator()(T *p) const { destroy(p); }
};
using Engine = std::shared_ptr<EmintEngine>;
using Basis = std::shared_ptr<EmintBasis>;
using Ecp = std::unique_ptr<EmintEcp, Deleter<emint_ecp_destroy>>;

/// The CPU engine, which holds the compiled kernels, so there is one for all
/// bases. It is replaced when the number of threads changes.
Engine cpu() {
  static std::mutex mutex;
  static Engine engine;
  static int threads = 0;
  std::lock_guard lock(mutex);
  const int wanted = std::max(1, occ::parallel::get_num_threads());
  if (!engine || threads != wanted) {
    engine = Engine(emint_engine_create(wanted), emint_engine_destroy);
    if (!engine)
      fail("creating the engine");
    threads = wanted;
  }
  return engine;
}

/// The GPU engine, for one thread at a time.
class Gpu {
public:
  Gpu() : m_lock(mutex()) {
    static const std::unique_ptr<EmintGpuEngine,
                                 Deleter<emint_gpu_engine_destroy>>
        engine(emint_gpu_engine_create());
    if (!engine)
      fail("no usable GPU");
    m_engine = engine.get();
  }
  operator EmintGpuEngine *() const { return m_engine; }

private:
  static std::mutex &mutex() {
    static std::mutex m;
    return m;
  }
  std::lock_guard<std::mutex> m_lock;
  EmintGpuEngine *m_engine;
};

/// Matrices one after another, as emint takes and returns them.
class Packed {
public:
  Packed(Eigen::Index n, size_t count) : m_n(n), m_data(n, n * count) {}
  explicit Packed(const MatList &list) : Packed(list[0].rows(), list.size()) {
    for (size_t k = 0; k < list.size(); k++)
      m_data.middleCols(k * m_n, m_n) = list[k];
  }
  double *data() { return m_data.data(); }
  MatList unpack() const {
    MatList list(m_data.cols() / m_n);
    for (size_t k = 0; k < list.size(); k++)
      list[k] = m_data.middleCols(k * m_n, m_n);
    return list;
  }

private:
  Eigen::Index m_n;
  Mat m_data;
};

/// Orbital coefficients of each spin.
struct Orbitals {
  std::vector<const double *> data;
  std::vector<size_t> count;
  explicit Orbitals(const MatList &C) {
    for (const auto &c : C) {
      data.push_back(c.data());
      count.push_back(c.cols());
    }
  }
};

Basis make_basis(const gto::AOBasis &basis) {
  std::vector<uint8_t> l;
  std::vector<int32_t> atom, offset, count;
  std::vector<double> centres, exponents, coefficients;
  for (size_t s = 0; s < basis.size(); s++) {
    const auto &shell = basis[s];
    // libcint's Cartesian s and p functions include the factor of Y_lm, which
    // emint applies to spherical functions only.
    double scale = 1.0;
    if (!basis.is_pure() && shell.l <= 1)
      scale = std::sqrt((2 * shell.l + 1) / (4 * occ::constants::pi<double>));
    for (Eigen::Index c = 0; c < shell.contraction_coefficients.cols(); c++) {
      l.push_back(shell.l);
      atom.push_back(basis.shell_to_atom()[s]);
      offset.push_back(exponents.size());
      count.push_back(shell.exponents.size());
      for (int x = 0; x < 3; x++)
        centres.push_back(shell.origin(x));
      for (Eigen::Index p = 0; p < shell.exponents.size(); p++) {
        exponents.push_back(shell.exponents(p));
        coefficients.push_back(scale * shell.contraction_coefficients(p, c));
      }
    }
  }
  Basis result(emint_basis_create(l.size(), l.data(), atom.data(),
                                  centres.data(), offset.data(), count.data(),
                                  exponents.data(), coefficients.data(),
                                  basis.is_pure()),
               emint_basis_destroy);
  if (!result)
    fail("creating a basis");
  return result;
}

Ecp make_ecp(const gto::AOBasis &basis) {
  std::vector<int32_t> atom, l, power;
  std::vector<double> centres, exponents, coefficients;
  for (size_t s = 0; s < basis.ecp_size(); s++) {
    const auto &shell = basis.ecp_at(s);
    for (Eigen::Index p = 0; p < shell.exponents.size(); p++) {
      atom.push_back(basis.ecp_shell_to_atom()[s]);
      l.push_back(shell.l);
      power.push_back(
          p < shell.ecp_r_exponents.size() ? shell.ecp_r_exponents(p) : 2);
      for (int x = 0; x < 3; x++)
        centres.push_back(shell.origin(x));
      exponents.push_back(shell.exponents(p));
      coefficients.push_back(shell.contraction_coefficients(p, 0));
    }
  }
  Ecp result(emint_ecp_create(atom.size(), atom.data(), centres.data(),
                              l.data(), power.data(), exponents.data(),
                              coefficients.data()));
  if (!result)
    fail("creating the effective core potentials");
  return result;
}

Mat symmetrized(const Mat &H) { return 0.5 * (H + H.transpose()); }

// omega > 0 selects erf(omega r)/r
constexpr int32_t op = EMINT_OP_COULOMB;

class Fitted final : public FittedBackend {
public:
  Fitted(Basis ao, Basis aux, size_t natoms, bool gpu)
      : m_ao(std::move(ao)), m_aux(std::move(aux)),
        m_nbf(emint_basis_nbf(m_ao.get())), m_natoms(natoms), m_gpu(gpu) {}

  std::optional<MatList> coulomb(const MatList &P,
                                 const Options &o) const override {
    Packed p(P), j(m_nbf, P.size());
    run("fitted J", o, [&](auto engine, auto cpu_call, auto gpu_call) {
      return pick(engine, cpu_call, gpu_call)(
          engine, m_ao.get(), m_aux.get(), P.size(), p.data(), op, o.op.omega,
          o.op.precision, o.metric_ridge, j.data());
    }, emint_split_ri_j_with_ridge, emint_gpu_split_ri_j_with_ridge);
    return j.unpack();
  }

  std::optional<MatList> exchange(const MatList &C,
                                  const Options &o) const override {
    const Orbitals c(C);
    Packed k(m_nbf, C.size());
    run("fitted K", o, [&](auto engine, auto cpu_call, auto gpu_call) {
      return pick(engine, cpu_call, gpu_call)(
          engine, m_ao.get(), m_aux.get(), C.size(), c.data.data(),
          c.count.data(), op, o.op.omega, o.op.precision, o.metric_ridge,
          k.data());
    }, emint_ri_k_with_ridge, emint_gpu_ri_k_with_ridge);
    return k.unpack();
  }

  std::optional<Mat3N> coulomb_gradient(const Mat &P,
                                        const Options &o) const override {
    Mat3N g(3, m_natoms);
    if (m_gpu) {
      on_gpu("fitted J gradient", o, [&](EmintGpuEngine *gpu) {
        return emint_gpu_grad_ri_j(gpu, m_ao.get(), m_aux.get(), P.data(),
                                   m_natoms, op, o.op.omega, o.op.precision,
                                   o.metric_ridge, g.data());
      });
      return g;
    }
    if (o.metric_ridge != 0.0)
      return std::nullopt;
    check(emint_grad_ri_j(cpu().get(), m_ao.get(), m_aux.get(), P.data(),
                          m_natoms, op, o.op.omega, o.op.precision, g.data()),
          "fitted J gradient");
    return g;
  }

  std::optional<Mat> coulomb_hessian(const Mat &P,
                                     const Options &o) const override {
    Mat H(3 * m_natoms, 3 * m_natoms);
    if (m_gpu)
      on_gpu("fitted J Hessian", o, [&](EmintGpuEngine *gpu) {
        return emint_gpu_hess_ri_j(gpu, m_ao.get(), m_aux.get(), P.data(),
                                   m_natoms, op, o.op.omega, o.op.precision,
                                   o.metric_ridge, H.data());
      });
    else
      check(emint_hess_ri_j(cpu().get(), m_ao.get(), m_aux.get(), P.data(),
                            m_natoms, op, o.op.omega, o.metric_ridge,
                            H.data()),
            "fitted J Hessian");
    return symmetrized(H);
  }

  std::optional<MatList> coulomb_derivatives(const Mat &P,
                                             const Options &o) const override {
    Packed dj(m_nbf, 3 * m_natoms);
    if (m_gpu)
      on_gpu("fitted J derivatives", o, [&](EmintGpuEngine *gpu) {
        return emint_gpu_deriv_fock_ri_j(gpu, m_ao.get(), m_aux.get(),
                                         P.data(), m_natoms, op, o.op.omega,
                                         o.op.precision, o.metric_ridge,
                                         dj.data());
      });
    else
      check(emint_deriv_fock_ri_j(cpu().get(), m_ao.get(), m_aux.get(),
                                  P.data(), m_natoms, op, o.op.omega,
                                  o.metric_ridge, dj.data()),
            "fitted J derivatives");
    return dj.unpack();
  }

  std::optional<MatList> exchange_response(const Mat &C, const MatList &X,
                                           bool on_orbitals,
                                           const Options &o) const override {
    const Eigen::Index n = C.cols(), width = on_orbitals ? n : C.rows();
    Mat x(m_nbf, n * X.size()), k(m_nbf, width * X.size());
    for (size_t i = 0; i < X.size(); i++)
      x.middleCols(i * n, n) = X[i];
    auto arguments = [&](auto function, auto *engine, auto... precision) {
      return function(engine, m_ao.get(), m_aux.get(), C.data(), n, X.size(),
                      x.data(), on_orbitals, op, o.op.omega, o.op.precision,
                      o.metric_ridge, precision..., k.data());
    };
    run("fitted K response", o, [&](auto engine, auto cpu_call, auto gpu_call) {
      if constexpr (std::is_same_v<decltype(engine), EmintGpuEngine *>)
        return arguments(gpu_call, engine,
                         single_precision_response(o.response_tolerance));
      else
        return arguments(cpu_call, engine);
    }, emint_ri_k_response, emint_gpu_ri_k_response);
    MatList result;
    for (size_t i = 0; i < X.size(); i++)
      result.push_back(k.middleCols(i * width, width));
    return result;
  }

  bool has_fast_exchange_response() const override { return m_gpu; }

  std::optional<Mat3N> exchange_gradient(const MatList &C, double c_k,
                                         const Options &o) const override {
    const Orbitals c(C);
    Mat3N g(3, m_natoms);
    run("fitted K gradient", o, [&](auto engine, auto cpu_call, auto gpu_call) {
      return pick(engine, cpu_call, gpu_call)(
          engine, m_ao.get(), m_aux.get(), C.size(), c.data.data(),
          c.count.data(), c_k, m_natoms, op, o.op.omega, o.op.precision,
          o.metric_ridge, g.data());
    }, emint_grad_ri_k, emint_gpu_grad_ri_k);
    return g;
  }

  std::optional<Mat> exchange_hessian(const MatList &C, double c_k,
                                      const Options &o) const override {
    const Orbitals c(C);
    Mat H(3 * m_natoms, 3 * m_natoms);
    if (m_gpu)
      on_gpu("fitted K Hessian", o, [&](EmintGpuEngine *gpu) {
        return emint_gpu_hess_ri_k(gpu, m_ao.get(), m_aux.get(), C.size(),
                                   c.data.data(), c.count.data(), c_k,
                                   m_natoms, op, o.op.omega, o.op.precision,
                                   o.metric_ridge, H.data());
      });
    else
      check(emint_hess_ri_k(cpu().get(), m_ao.get(), m_aux.get(), C.size(),
                            c.data.data(), c.count.data(), c_k, m_natoms, op,
                            o.op.omega, o.metric_ridge, H.data()),
            "fitted K Hessian");
    return symmetrized(H);
  }

  std::optional<MatList> exchange_derivatives(const Mat &C,
                                              const Options &o) const override {
    Packed dk(m_nbf, 3 * m_natoms);
    if (m_gpu)
      on_gpu("fitted K derivatives", o, [&](EmintGpuEngine *gpu) {
        return emint_gpu_deriv_fock_ri_k(gpu, m_ao.get(), m_aux.get(),
                                         C.data(), C.cols(), m_natoms, op,
                                         o.op.omega, o.op.precision,
                                         o.metric_ridge, dk.data());
      });
    else
      check(emint_deriv_fock_ri_k(cpu().get(), m_ao.get(), m_aux.get(),
                                  C.data(), C.cols(), m_natoms, op,
                                  o.op.omega, o.metric_ridge, dk.data()),
            "fitted K derivatives");
    return dk.unpack();
  }

private:
  template <typename E, typename C, typename G>
  static auto pick(E *, C cpu_call, G gpu_call) {
    if constexpr (std::is_same_v<E, EmintGpuEngine>)
      return gpu_call;
    else
      return cpu_call;
  }

  static int32_t mode(const Options &o) {
    switch (o.store) {
    case Options::Store::Direct:
      return EMINT_DF_DIRECT;
    case Options::Store::Stored:
      return EMINT_DF_STORED;
    default:
      return EMINT_DF_AUTO;
    }
  }

  template <typename F>
  static void on_cpu(const char *what, const Options &o, F &&call) {
    const size_t bytes = o.store == Options::Store::Stored
                             ? std::numeric_limits<size_t>::max()
                             : o.max_store_bytes;
    // the mode belongs to the engine, which all fitted bases share
    std::lock_guard lock(s_mode);
    const auto engine = cpu();
    check(emint_engine_set_df_mode(engine.get(), mode(o), bytes), what);
    check(call(engine.get()), what);
  }

  template <typename F>
  static void on_gpu(const char *what, const Options &o, F &&call) {
    Gpu gpu;
    // the limit is for main memory
    check(emint_gpu_engine_set_df_mode(gpu, mode(o), 0), what);
    check(call(static_cast<EmintGpuEngine *>(gpu)), what);
  }

  template <typename F, typename C, typename G>
  void run(const char *what, const Options &o, F &&call, C cpu_call,
           G gpu_call) const {
    if (m_gpu) {
      on_gpu(what, o, [&](EmintGpuEngine *gpu) {
        return call(gpu, cpu_call, gpu_call);
      });
    } else {
      on_cpu(what, o, [&](const EmintEngine *engine) {
        return call(engine, cpu_call, gpu_call);
      });
    }
  }

  inline static std::mutex s_mode;
  Basis m_ao, m_aux;
  size_t m_nbf, m_natoms;
  bool m_gpu;
};

class Backend final : public IntegralBackend {
public:
  Backend(const gto::AOBasis &basis, bool gpu)
      : m_basis(make_basis(basis)), m_nbf(basis.nbf()),
        m_natoms(basis.atoms().size()), m_l_max(basis.l_max()), m_gpu(gpu) {
    if (basis.have_ecps())
      m_ecp = make_ecp(basis);
    const auto &core = basis.ecp_electrons();
    for (size_t a = 0; a < m_natoms; a++) {
      const auto &atom = basis.atoms()[a];
      const bool reduced = m_ecp && a < core.size();
      const int z = atom.atomic_number - (reduced ? core[a] : 0);
      m_charges.insert(m_charges.end(), {double(z), atom.x, atom.y, atom.z});
      m_charge_atoms.push_back(a);
    }
  }

  std::unique_ptr<FittedBackend>
  fitted(const gto::AOBasis &aux) const override {
    if (!orbital() || aux.l_max() > max_fitting_l)
      return nullptr;
    return std::make_unique<Fitted>(m_basis, make_basis(aux), m_natoms, m_gpu);
  }

  std::optional<Mat> one_electron(Op which, double omega) const override {
    if (m_l_max > max_fitting_l || omega < 0.0)
      return std::nullopt;
    const auto engine = cpu();
    Mat M(m_nbf, m_nbf);
    switch (which) {
    case Op::overlap:
      check(emint_overlap(engine.get(), m_basis.get(), M.data()), "overlap");
      return M;
    case Op::kinetic:
      check(emint_kinetic(engine.get(), m_basis.get(), M.data()), "kinetic");
      return M;
    case Op::nuclear:
      check(emint_nuclear(engine.get(), m_basis.get(), m_natoms,
                          m_charges.data(), 0.0, M.data()),
            "nuclear attraction");
      return M;
    case Op::coulomb:
      check(emint_coulomb_2c(engine.get(), m_basis.get(), op, omega, M.data()),
            "two-centre Coulomb");
      return M;
    default:
      return std::nullopt;
    }
  }

  std::optional<Mat3N> one_electron_gradient(const Mat &P,
                                             const Mat &W) const override {
    if (!orbital())
      return std::nullopt;
    Mat3N g(3, m_natoms);
    check(emint_grad_1e(cpu().get(), m_basis.get(), P.data(), W.data(),
                        m_natoms, m_charges.data(), m_charge_atoms.data(),
                        m_natoms, 0.0, g.data()),
          "one-electron gradient");
    return g;
  }

  std::optional<Mat> one_electron_hessian(const Mat &P,
                                          const Mat &W) const override {
    if (!orbital())
      return std::nullopt;
    Mat H(3 * m_natoms, 3 * m_natoms);
    check(emint_hess_1e(cpu().get(), m_basis.get(), P.data(), W.data(),
                        m_natoms, m_charges.data(), m_charge_atoms.data(),
                        m_natoms, 0.0, H.data()),
          "one-electron Hessian");
    return symmetrized(H);
  }

  std::optional<std::pair<MatList, MatList>>
  one_electron_derivatives() const override {
    if (!orbital())
      return std::nullopt;
    Packed S(m_nbf, 3 * m_natoms), H(m_nbf, 3 * m_natoms);
    check(emint_deriv_fock_1e(cpu().get(), m_basis.get(), m_natoms,
                              m_charges.data(), m_charge_atoms.data(), m_natoms,
                              0.0, S.data(), H.data()),
          "one-electron derivatives");
    return std::pair{S.unpack(), H.unpack()};
  }

  std::optional<Mat> ecp() const override {
    if (!m_ecp || !orbital())
      return std::nullopt;
    Mat V(m_nbf, m_nbf);
    check(emint_ecp_matrix(cpu().get(), m_basis.get(), m_ecp.get(), V.data()),
          "effective core potential");
    return V;
  }

  std::optional<Mat3N> ecp_gradient(const Mat &P) const override {
    if (!m_ecp || !orbital())
      return std::nullopt;
    Mat3N g(3, m_natoms);
    check(emint_ecp_grad(cpu().get(), m_basis.get(), m_ecp.get(), P.data(),
                         m_natoms, g.data()),
          "effective core potential gradient");
    return g;
  }

  std::optional<Mat> ecp_hessian(const Mat &P) const override {
    if (!m_ecp || !orbital())
      return std::nullopt;
    Mat H(3 * m_natoms, 3 * m_natoms);
    check(emint_ecp_hess(cpu().get(), m_basis.get(), m_ecp.get(), P.data(),
                         m_natoms, H.data()),
          "effective core potential Hessian");
    return symmetrized(H);
  }

  std::optional<MatList> ecp_derivatives() const override {
    if (!m_ecp || !orbital())
      return std::nullopt;
    Packed dV(m_nbf, 3 * m_natoms);
    check(emint_ecp_deriv_matrices(cpu().get(), m_basis.get(), m_ecp.get(),
                                   m_natoms, dV.data()),
          "effective core potential derivatives");
    return dV.unpack();
  }

  std::optional<JKMatrices>
  coulomb_exchange(const MatList &P, bool coulomb, bool exchange,
                   const TwoElectronOperator &o) const override {
    if (!orbital())
      return std::nullopt;
    Packed p(P), j(m_nbf, coulomb ? P.size() : 0),
        k(m_nbf, exchange ? P.size() : 0);
    auto call = [&](auto function, auto *engine) {
      check(function(engine, m_basis.get(), P.size(), p.data(), coulomb,
                     exchange, op, o.omega, o.precision,
                     coulomb ? j.data() : nullptr,
                     exchange ? k.data() : nullptr),
            "J and K");
    };
    if (m_gpu) {
      Gpu gpu;
      call(emint_gpu_direct_jk, static_cast<EmintGpuEngine *>(gpu));
    } else {
      call(emint_direct_jk, cpu().get());
    }
    return JKMatrices{j.unpack(), k.unpack()};
  }

  std::optional<Mat3N>
  jk_gradient(const JKEnergy &e, const TwoElectronOperator &o) const override {
    if (!orbital())
      return std::nullopt;
    Packed spin(e.spin);
    Mat3N g(3, m_natoms);
    auto call = [&](auto function, auto *engine) {
      check(function(engine, m_basis.get(), e.total.data(), e.spin.size(),
                     spin.data(), e.c_j, e.c_k, m_natoms, op, o.omega,
                     o.precision, g.data()),
            "J and K gradient");
    };
    if (m_gpu) {
      Gpu gpu;
      call(emint_gpu_grad_4c_jk, static_cast<EmintGpuEngine *>(gpu));
    } else {
      call(emint_grad_4c_jk, cpu().get());
    }
    return g;
  }

  std::optional<Mat> jk_hessian(const JKEnergy &e,
                                const TwoElectronOperator &o) const override {
    if (!orbital())
      return std::nullopt;
    Packed spin(e.spin);
    Mat H(3 * m_natoms, 3 * m_natoms);
    check(emint_hess_4c_jk(cpu().get(), m_basis.get(), e.total.data(),
                           e.spin.size(), spin.data(), e.c_j, e.c_k, m_natoms,
                           op, o.omega, o.precision, H.data()),
          "J and K Hessian");
    return symmetrized(H);
  }

  std::optional<JKMatrices>
  jk_derivatives(const Mat &P, bool coulomb, bool exchange,
                 const TwoElectronOperator &o) const override {
    if (!orbital())
      return std::nullopt;
    Packed j(m_nbf, coulomb ? 3 * m_natoms : 0),
        k(m_nbf, exchange ? 3 * m_natoms : 0);
    check(emint_deriv_fock_4c_jk(cpu().get(), m_basis.get(), P.data(), coulomb,
                                 exchange, m_natoms, op, o.omega, o.precision,
                                 coulomb ? j.data() : nullptr,
                                 exchange ? k.data() : nullptr),
          "J and K derivatives");
    return JKMatrices{j.unpack(), k.unpack()};
  }

  // The CPU's own code is as fast as emint's
  std::optional<Mat> grid_density(const Mat3N &points, const Mat &P, int order,
                                  double threshold,
                                  bool change) const override {
    if (!grid_on_gpu())
      return std::nullopt;
    Mat rho = Mat::Zero(points.cols(), order == 0 ? 1 : order == 1 ? 4 : 5);
    auto column = [&](int i) {
      return i < rho.cols() ? rho.col(i).data() : nullptr;
    };
    Gpu gpu;
    check(emint_gpu_grid_rho_from_d(
              gpu, m_basis.get(), points.cols(), points.data(), P.data(),
              order > 0, order > 1, threshold, change, column(0), column(1),
              column(2), column(3), column(4)),
          "density on a grid");
    return rho;
  }

  std::optional<Mat> grid_potential(const Mat3N &points, const Mat &c,
                                    double threshold,
                                    bool change) const override {
    if (!grid_on_gpu())
      return std::nullopt;
    const Potentials v(c);
    Mat V(m_nbf, m_nbf);
    Gpu gpu;
    check(emint_gpu_grid_vxc(gpu, m_basis.get(), points.cols(), points.data(),
                             v.ones.data(), v.rho.data(), v.sigma(),
                             v.gradient(0), v.gradient(1), v.gradient(2),
                             v.tau(), threshold, change, V.data()),
          "potential on a grid");
    return V;
  }

  std::optional<std::vector<Mat>>
  grid_response(const Mat3N &points, const Mat &kernel, int order, int nspin,
                const std::vector<Mat> &P1, double threshold,
                double tolerance) const override {
    if (!grid_on_gpu())
      return std::nullopt;
    Packed p(P1), v(m_nbf, P1.size());
    Gpu gpu;
    check(emint_gpu_grid_response(gpu, m_basis.get(), points.cols(),
                                  points.data(), kernel.data(), order, nspin,
                                  P1.size(), p.data(), threshold,
                                  single_precision_response(tolerance),
                                  v.data()),
          "response on a grid");
    return v.unpack();
  }

  std::optional<MovingGrid> grid_moving(const MovingPoints &p, const Mat &C,
                                        const std::vector<size_t> &n_occ,
                                        double threshold,
                                        bool hessian) const override {
    if (!grid_on_gpu())
      return std::nullopt;
    const Eigen::Index n3 = p.weights.cols(), size = C.size();
    MovingGrid out;
    Mat v(hessian ? 0 : size, hessian ? 0 : n3);
    if (hessian)
      out.hessian = Mat(n3, n3);
    Gpu gpu;
    check(emint_gpu_grid_moving(
              gpu, m_basis.get(), p.points.cols(), p.points.data(), p.atom,
              n3 / 3, p.order, p.factors.data(), p.kernel.data(),
              p.weights.data(), n_occ.size(), n_occ.data(), C.data(), threshold,
              1, hessian ? nullptr : v.data(),
              hessian ? out.hessian.data() : nullptr),
          "derivatives on a grid");
    if (hessian)
      return out;
    // the spins one after another, each with all coordinates
    out.potentials.assign(n3, Mat(C.rows(), C.cols()));
    const double *from = v.data();
    Eigen::Index first = 0;
    for (Eigen::Index n : n_occ) {
      for (auto &m : out.potentials) {
        m.middleCols(first, n) = Eigen::Map<const Mat>(from, C.rows(), n);
        from += C.rows() * n;
      }
      first += n;
    }
    return out;
  }

  std::optional<GridGradient> grid_gradient(const Mat3N &points, const Mat &c,
                                            const Mat &P, double threshold,
                                            bool points_move) const override {
    if (!grid_on_gpu())
      return std::nullopt;
    const Potentials v(c);
    GridGradient g{Mat3N(3, m_nbf), Mat3N(3, points.cols())};
    Gpu gpu;
    check(emint_gpu_grid_gradient(
              gpu, m_basis.get(), points.cols(), points.data(), v.ones.data(),
              P.data(), v.rho.data(), v.sigma(), v.gradient(0), v.gradient(1),
              v.gradient(2), v.tau(), threshold, points_move,
              g.functions.data(), g.points.data()),
          "gradient on a grid");
    return g;
  }

  std::optional<MatList>
  seminumerical_exchange(const Mat3N &points, const Vec &weights,
                         const MatList &P,
                         const TwoElectronOperator &o,
                         bool change,
                         double response_tolerance) const override {
    if (!orbital())
      return std::nullopt;
    // The screen is absolute, so densities are scaled to unit size and K
    // scaled back: small ones, such as late CPHF search directions, would
    // otherwise lose pairs and K stop being linear.
    MatList unit;
    std::vector<double> scale;
    for (const Mat &d : P) {
      const double m = d.cwiseAbs().maxCoeff();
      scale.push_back(m > 0.0 ? m : 1.0);
      unit.push_back(d / scale.back());
    }
    Packed p(unit), k(m_nbf, P.size());
    const bool single_precision =
        large() && (change || single_precision_response(response_tolerance));
    auto call = [&](auto function, auto *engine) {
      check(function(engine, m_basis.get(), points.cols(), points.data(),
                     weights.data(), P.size(), p.data(), 1, o.omega,
                     o.precision, single_precision, k.data()),
            "seminumerical exchange");
    };
    if (m_gpu) {
      Gpu gpu;
      call(emint_gpu_cosx_k, static_cast<EmintGpuEngine *>(gpu));
    } else {
      call(emint_cosx_k, cpu().get());
    }
    MatList K = k.unpack();
    for (size_t i = 0; i < K.size(); i++)
      K[i] *= scale[i];
    return K;
  }

  // emint has this only for GPUs. Single precision changes it by about 1e-8.
  std::optional<SeminumericalGradient>
  seminumerical_exchange_gradient(const Mat3N &points, const Vec &weights,
                                  const std::vector<int> &point_atoms,
                                  const MatList &P,
                                  const TwoElectronOperator &o) const override {
    if (!large() || !orbital())
      return std::nullopt;
    Packed p(P);
    SeminumericalGradient g{Mat3N(3, m_natoms), Vec(points.cols())};
    Gpu gpu;
    check(emint_gpu_cosx_gradient(gpu, m_basis.get(), points.cols(),
                                  points.data(), weights.data(),
                                  point_atoms.data(), m_natoms, P.size(),
                                  p.data(), o.omega, o.precision, 1,
                                  g.atoms.data(), g.weights.data()),
          "seminumerical exchange gradient");
    return g;
  }

  // Also for few functions, but in double precision. Single precision changes
  // the derivatives by about 1e-7.
  std::optional<SeminumericalMoving>
  seminumerical_exchange_moving(const PointsOfAtoms &p, const Mat &C,
                                const Mat &Q, const Mat &N,
                                const Mat &Q_changes,
                                const TwoElectronOperator &o) const override {
    if (!m_gpu || !orbital())
      return std::nullopt;
    const Eigen::Index n3 = p.weight_changes.cols(), nocc = C.cols();
    SeminumericalMoving out{Mat(n3, n3), Vec(p.points.cols()), {}};
    std::array<Mat, 3> parts;
    parts.fill(Mat(C.size(), n3));
    Gpu gpu;
    check(emint_gpu_cosx_moving(
              gpu, m_basis.get(), p.points.cols(), p.points.data(),
              p.weights.data(), p.atoms.data(), n3 / 3,
              p.weight_changes.data(), nocc, C.data(), Q.data(), N.data(),
              Q_changes.data(), o.omega, o.precision, large(),
              out.hessian.data(), out.energies.data(), parts[0].data(),
              parts[1].data(), parts[2].data()),
          "derivatives of seminumerical exchange");
    for (Eigen::Index x = 0; x < n3; x++) {
      Mat &m = out.matrices.emplace_back(C.rows(), 3 * nocc);
      for (size_t i = 0; i < parts.size(); i++)
        m.middleCols(i * nocc, nocc) = Eigen::Map<const Mat>(
            parts[i].col(x).data(), C.rows(), nocc);
    }
    return out;
  }

  std::optional<MatList> grid_overlap_moving(const PointsOfAtoms &p,
                                             const Mat &Y) const override {
    if (!m_gpu || !orbital())
      return std::nullopt;
    const Eigen::Index n3 = p.weight_changes.cols();
    Mat all(Y.size(), n3);
    Gpu gpu;
    check(emint_gpu_grid_overlap_moving(
              gpu, m_basis.get(), p.points.cols(), p.points.data(),
              p.weights.data(), p.atoms.data(), n3 / 3,
              p.weight_changes.data(), Y.cols(), Y.data(), all.data()),
          "derivatives of a numerical overlap");
    MatList out;
    for (Eigen::Index x = 0; x < n3; x++)
      out.push_back(
          Eigen::Map<const Mat>(all.col(x).data(), Y.rows(), Y.cols()));
    return out;
  }

private:
  /// The potentials of emint for the factors c, which are weight * v_rho / 2,
  /// 2 weight * v_sigma * gradient and weight * v_tau / 4.
  struct Potentials {
    explicit Potentials(const Mat &c)
        : c(c), ones(Vec::Ones(c.rows())), rho(2 * c.col(0)),
          halves(Vec::Constant(c.rows(), 0.5)),
          kinetic(c.cols() > 4 ? Vec(4 * c.col(4)) : Vec()) {}
    const double *sigma() const {
      return c.cols() > 1 ? halves.data() : nullptr;
    }
    const double *gradient(int i) const {
      return c.cols() > 1 ? c.col(1 + i).data() : nullptr;
    }
    const double *tau() const {
      return kinetic.size() ? kinetic.data() : nullptr;
    }
    const Mat &c;
    Vec ones, rho, halves, kinetic;
  };

  bool orbital() const { return m_l_max <= max_orbital_l; }
  /// For few functions, loading the kernels of densities and potentials on
  /// grids takes longer than the CPU does, and single precision gains nothing.
  bool large() const { return m_gpu && m_nbf >= 100; }
  bool grid_on_gpu() const { return large() && orbital(); }

  Basis m_basis;
  Ecp m_ecp;
  size_t m_nbf, m_natoms;
  int m_l_max;
  bool m_gpu;
  std::vector<double> m_charges; ///< Z, x, y, z of each atom
  std::vector<int32_t> m_charge_atoms;
};

} // namespace

void require_gpu() { Gpu gpu; }

std::optional<core::SymmetricEigenResult> gpu_eigh(const Mat &A) {
  const Eigen::Index n = A.rows();
  core::SymmetricEigenResult result{Vec(n), Mat(n, n)};
  Gpu gpu;
  if (emint_gpu_dsyevd(gpu, n, A.data(), result.eigenvalues.data(),
                       result.eigenvectors.data()) != 0) {
    occ::log::warn("GPU eigensolver failed; using the CPU");
    return std::nullopt;
  }
  return result;
}

std::unique_ptr<IntegralBackend> make_backend(const gto::AOBasis &basis,
                                              bool gpu) {
  return std::make_unique<Backend>(basis, gpu);
}

} // namespace occ::qm::emint
