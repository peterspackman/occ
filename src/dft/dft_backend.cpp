#include <occ/core/parallel.h>
#include <occ/dft/dft.h>
#include <occ/gto/density.h>
#include "detail/xc_kernel.h"

namespace occ::dft {

namespace {
double max_difference(const Mat &a, const Mat &b) {
  return (a - b).cwiseAbs().maxCoeff();
}

struct Sums {
  double energy{0}, alpha{0}, beta{0};
};

/// Rows of each spin's density, in the columns of occ::density::evaluate_density.
/// The Laplacian is zero, as no functional here needs it.
template <int order>
Mat leaf_density(const Mat &rho, Eigen::Index n, Eigen::Index first,
                 Eigen::Index m) {
  const Eigen::Index nspin = rho.rows() / n, plain = order > 0 ? 4 : 1;
  Mat r = Mat::Zero(nspin * m, occ::density::num_components(order));
  for (Eigen::Index s = 0; s < nspin; s++) {
    const auto from = rho.middleRows(s * n + first, m);
    auto to = r.middleRows(s * m, m);
    to.leftCols(plain) = from.leftCols(plain);
    if constexpr (order > 1)
      to.col(5) = from.col(4);
  }
  return r;
}

/// The factors of the potential matrix for the density `rho` of all points, and
/// if wanted, the energy density of each.
template <int order, SpinorbitalKind kind>
Mat evaluate_leaves(const occ::numint::SpatialGridHierarchy &leaves,
                    const Mat &rho, const std::vector<DensityFunctional> &funcs,
                    double density_threshold, Sums &total,
                    Vec *energy_density = nullptr) {
  const Vec &weights = leaves.sorted_weights();
  const Eigen::Index n = weights.size();
  const int nspin = rho.rows() / n;
  Mat factors = Mat::Zero(rho.rows(), rho.cols());
  occ::parallel::thread_local_storage<Sums> sums([] { return Sums{}; });
  occ::parallel::parallel_for(size_t(0), leaves.num_leaves(), [&](size_t i) {
    const auto &leaf = leaves.leaves()[i];
    const Eigen::Index m = leaf.count;
    if (m == 0)
      return;
    const Mat r = leaf_density<order>(rho, n, leaf.offset, m);
    Mat c;
    auto &sum = sums.local();
    if (kernels::evaluate_points<order, kind>(
            r, weights.segment(leaf.offset, m), funcs, density_threshold, c,
            sum.energy, sum.alpha, sum.beta,
            energy_density ? energy_density->data() + leaf.offset : nullptr))
      for (int s = 0; s < nspin; s++)
        factors.middleRows(s * n + leaf.offset, m) = c.middleRows(s * m, m);
  });
  for (const auto &s : sums) {
    total.energy += s.energy;
    total.alpha += s.alpha;
    total.beta += s.beta;
  }
  return factors;
}

/// The matrices that give the changes of the potential factors of all spins
/// from those of the density, see IntegralBackend::grid_response.
template <int order, SpinorbitalKind kind>
Mat response_kernel(const occ::numint::SpatialGridHierarchy &leaves,
                    const Mat &rho, const std::vector<DensityFunctional> &funcs,
                    double density_threshold) {
  const Vec &weights = leaves.sorted_weights();
  const Eigen::Index n = weights.size();
  constexpr int terms = num_potential_factors(order);
  constexpr int nspin = kind == SpinorbitalKind::Unrestricted ? 2 : 1;
  constexpr int dim = nspin * terms;
  Mat kernel = Mat::Zero(n, dim * dim);
  occ::parallel::parallel_for(size_t(0), leaves.num_leaves(), [&](size_t li) {
    const auto &leaf = leaves.leaves()[li];
    const Eigen::Index m = leaf.count;
    if (m == 0)
      return;
    const Mat r = leaf_density<order>(rho, n, leaf.offset, m);
    Array total = r.col(0).head(m);
    if constexpr (nspin == 2)
      total += r.col(0).tail(m).array();
    if (total.maxCoeff() < density_threshold || funcs.empty())
      return;
    const auto f = detail::second_derivatives<kind, order>(funcs, r);
    const Array w = detail::screened_weights(
        weights.segment(leaf.offset, m), total, density_threshold);
    auto set = [&](int i, int j, const Array &v) {
      kernel.col(i + dim * j).segment(leaf.offset, m) = w * v;
    };
    if constexpr (nspin == 1) {
      set(0, 0, 0.5 * f.v2rho2.col(0).array());
      if constexpr (order > 0) {
        const Array d[3] = {r.col(1), r.col(2), r.col(3)};
        const Array vs = f.vsigma.col(0), frs = f.v2rhosigma.col(0),
                    fss = f.v2sigma2.col(0);
        for (int i = 0; i < 3; i++) {
          set(0, 1 + i, frs * d[i]);
          set(1 + i, 0, 2 * frs * d[i]);
          for (int j = 0; j < 3; j++) {
            Array v = 4 * fss * d[i] * d[j];
            if (i == j)
              v += 2 * vs;
            set(1 + i, 1 + j, v);
          }
          if constexpr (order > 1) {
            set(1 + i, 4, 2 * f.v2sigmatau.col(0).array() * d[i]);
            set(4, 1 + i, 0.5 * f.v2sigmatau.col(0).array() * d[i]);
          }
        }
        if constexpr (order > 1) {
          set(0, 4, 0.5 * f.v2rhotau.col(0).array());
          set(4, 0, 0.25 * f.v2rhotau.col(0).array());
          set(4, 4, 0.25 * f.v2tau2.col(0).array());
        }
      }
    } else {
      // the response to each change in turn
      const detail::SpinKernel<order> spins(f, r);
      Mat r1[2], g1[2][3], t1[2], dvr[2], dV[2][3], dvt[2];
      auto unit = [&](int j) {
        Mat u = Mat::Zero(m, dim);
        u.col(j).setOnes();
        return u;
      };
      for (int s = 0; s < 2; s++) {
        r1[s] = unit(s * terms);
        for (int i = 0; i < 3 && order > 0; i++)
          g1[s][i] = unit(s * terms + 1 + i);
        if (order > 1)
          t1[s] = unit(s * terms + 4);
      }
      spins.apply(r1, g1, t1, dvr, dV, dvt);
      for (int s = 0; s < 2; s++)
        for (int j = 0; j < dim; j++) {
          set(s * terms, j, 0.5 * dvr[s].col(j).array());
          for (int i = 0; i < 3 && order > 0; i++)
            set(s * terms + 1 + i, j, dV[s][i].col(j).array());
          if (order > 1)
            set(s * terms + 4, j, 0.25 * dvt[s].col(j).array());
        }
    }
  });
  return kernel;
}
} // namespace

const qm::IntegralBackend *
DFT::xc_backend(const std::vector<DensityFunctional> &funcs) const {
  const bool possible =
      m_xc_screening_threshold > 0.0 &&
      std::none_of(funcs.begin(), funcs.end(),
                   [](const auto &f) { return f.needs_laplacian(); });
  return possible ? m_hf.integral_engine().backend() : nullptr;
}

bool DFT::has_backend_reference(const Mat &P, const Mat3N &points,
                                Eigen::Index columns) const {
  const auto &reference = m_backend_reference;
  return reference && reference->P.rows() == P.rows() &&
         reference->P.cols() == P.cols() &&
         reference->points.cols() == points.cols() &&
         reference->factors.cols() == columns &&
         reference->points == points;
}

std::optional<Mat> DFT::density_on_backend(const qm::IntegralBackend &backend,
                                           const Mat &P, const Mat3N &points,
                                           int order, bool change) const {
  const Eigen::Index n = points.cols(), nbf = P.cols();
  const int nspin = P.rows() / nbf;
  Mat rho(nspin * n, num_potential_factors(order));
  const Mat dP = change ? Mat(P - m_backend_reference->P) : P;
  for (int s = 0; s < nspin; s++) {
    const auto rho_s =
        backend.grid_density(points, dP.middleRows(s * nbf, nbf), order,
                             m_xc_screening_threshold, change);
    if (!rho_s)
      return std::nullopt;
    rho.middleRows(s * n, n) = *rho_s;
  }
  if (change)
    rho += m_backend_reference->rho;
  return rho;
}

template <int order, SpinorbitalKind kind>
std::optional<Mat>
DFT::vxc_on_backend(const Mat &P, const occ::numint::MolecularGridPoints &grid,
                    const std::vector<DensityFunctional> &funcs) {
  const auto *backend = xc_backend(funcs);
  if (!backend)
    return std::nullopt;
  const auto &leaves = grid.get_hierarchy();
  const Mat3N &points = leaves.sorted_points();
  const Eigen::Index n = points.cols(), nbf = P.cols();
  const int nspin = P.rows() / nbf;

  const auto reference = m_backend_reference;
  const bool change =
      has_backend_reference(P, points, num_potential_factors(order)) &&
      qm::is_small_change(max_difference(P, reference->P),
                          max_difference(P, m_backend_last_density));
  auto rho = density_on_backend(*backend, P, points, order, change);
  if (!rho)
    return std::nullopt;
  Sums total;
  Mat factors = evaluate_leaves<order, kind>(leaves, *rho, funcs,
                                             m_density_threshold, total);

  const Mat dc = change ? Mat(factors - reference->factors) : factors;
  Mat V(P.rows(), nbf);
  for (int s = 0; s < nspin; s++) {
    const auto V_s = backend->grid_potential(points, dc.middleRows(s * n, n),
                                             m_xc_screening_threshold, change);
    if (!V_s)
      return std::nullopt;
    V.middleRows(s * nbf, nbf) = *V_s;
  }
  if (change)
    V += reference->V;
  else
    m_backend_reference = std::make_shared<BackendReference>(
        BackendReference{points, P, *std::move(rho), std::move(factors), V});

  m_backend_last_density = P;
  m_exc_dft = total.energy;
  occ::log::debug("Total density: alpha = {} beta = {}", total.alpha,
                  total.beta);
  return V;
}

template <int order, SpinorbitalKind kind>
std::optional<Mat3N> DFT::xc_gradient_on_backend(
    const Mat &P, const occ::numint::MolecularGridPoints &grid,
    const std::vector<DensityFunctional> &funcs,
    const std::vector<int> &point_atom, Vec &energy_density) const {
  const auto *backend = xc_backend(funcs);
  if (!backend)
    return std::nullopt;
  const auto &leaves = grid.get_hierarchy();
  const Mat3N &points = leaves.sorted_points();
  const Eigen::Index n = points.cols(), nbf = P.cols();
  // unlike the convergence of an SCF, a gradient can do with any such change
  const bool change =
      has_backend_reference(P, points, num_potential_factors(order)) &&
      max_difference(P, m_backend_reference->P) < 0.1;
  const auto rho = density_on_backend(*backend, P, points, order, change);
  if (!rho)
    return std::nullopt;
  Sums total;
  Vec energies = Vec::Zero(n);
  const Mat factors = evaluate_leaves<order, kind>(
      leaves, *rho, funcs, m_density_threshold, total, &energies);

  const auto &bf_atom = m_hf.aobasis().bf_to_atom();
  const auto &order_of_points = leaves.permutation();
  Mat3N gradient = Mat3N::Zero(3, m_hf.atoms().size());
  for (Eigen::Index s = 0; s < P.rows() / nbf; s++) {
    const auto g = backend->grid_gradient(points, factors.middleRows(s * n, n),
                                          P.middleRows(s * nbf, nbf),
                                          m_xc_screening_threshold,
                                          m_grid_response);
    if (!g)
      return std::nullopt;
    for (Eigen::Index i = 0; i < nbf; i++)
      gradient.col(bf_atom[i]) += g->functions.col(i);
    if (m_grid_response)
      for (Eigen::Index i = 0; i < n; i++)
        gradient.col(point_atom[order_of_points[i]]) += g->points.col(i);
  }
  for (Eigen::Index i = 0; i < n; i++)
    energy_density(order_of_points[i]) = energies(i);
  return gradient;
}

std::optional<std::vector<Mat>> DFT::xc_response_on_backend(
    const Mat &P, const std::vector<Mat> &P1,
    const occ::numint::MolecularGridPoints &grid) const {
  const int nspin = P.rows() / P.cols(), order = density_derivative();
  const auto &funcs =
      nspin == 2 ? m_method.functionals_polarized : m_method.functionals;
  const auto *backend = xc_backend(funcs);
  if (!backend)
    return std::nullopt;
  const auto &leaves = grid.get_hierarchy();
  const Mat3N &points = leaves.sorted_points();
  const bool change =
      has_backend_reference(P, points, num_potential_factors(order)) &&
      max_difference(P, m_backend_reference->P) < 0.1;
  const auto rho = density_on_backend(*backend, P, points, order, change);
  if (!rho)
    return std::nullopt;
  auto kernel = [&]<SpinorbitalKind kind>() {
    auto f = order == 0   ? response_kernel<0, kind>
             : order == 1 ? response_kernel<1, kind>
                          : response_kernel<2, kind>;
    return f(leaves, *rho, funcs, m_density_threshold);
  };
  const Mat K =
      nspin == 2 ? kernel.template operator()<SpinorbitalKind::Unrestricted>()
                 : kernel.template operator()<SpinorbitalKind::Restricted>();
  return backend->grid_response(points, K, order, nspin, P1,
                                m_xc_screening_threshold);
}

#define INSTANTIATE(order, kind)                                               \
  template std::optional<Mat>                                                  \
  DFT::vxc_on_backend<order, SpinorbitalKind::kind>(                           \
      const Mat &, const occ::numint::MolecularGridPoints &,                   \
      const std::vector<DensityFunctional> &);                                 \
  template std::optional<Mat3N>                                                \
  DFT::xc_gradient_on_backend<order, SpinorbitalKind::kind>(                   \
      const Mat &, const occ::numint::MolecularGridPoints &,                   \
      const std::vector<DensityFunctional> &, const std::vector<int> &, Vec &) \
      const;
INSTANTIATE(0, Restricted)
INSTANTIATE(1, Restricted)
INSTANTIATE(2, Restricted)
INSTANTIATE(0, Unrestricted)
INSTANTIATE(1, Unrestricted)
INSTANTIATE(2, Unrestricted)
#undef INSTANTIATE

} // namespace occ::dft
