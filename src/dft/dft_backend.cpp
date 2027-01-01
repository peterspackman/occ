#include <occ/core/parallel.h>
#include <occ/dft/dft.h>
#include <occ/gto/density.h>

namespace occ::dft {

namespace {
double max_difference(const Mat &a, const Mat &b) {
  return (a - b).cwiseAbs().maxCoeff();
}
} // namespace

template <int order, SpinorbitalKind kind>
std::optional<Mat>
DFT::vxc_on_backend(const Mat &P, const occ::numint::MolecularGridPoints &grid,
                    const std::vector<DensityFunctional> &funcs) {
  const auto *backend = m_hf.integral_engine().backend();
  const double threshold = m_xc_screening_threshold;
  if (!backend || threshold <= 0.0 ||
      std::any_of(funcs.begin(), funcs.end(),
                  [](const auto &f) { return f.needs_laplacian(); }))
    return std::nullopt;

  const auto &leaves = grid.get_hierarchy();
  const Mat3N &points = leaves.sorted_points();
  const Vec &weights = leaves.sorted_weights();
  const Eigen::Index n = points.cols(), nbf = P.cols();
  const int nspin = kind == SpinorbitalKind::Unrestricted ? 2 : 1;

  const auto reference = m_backend_reference;
  const bool change =
      reference && reference->P.rows() == P.rows() &&
      reference->P.cols() == P.cols() && reference->points.cols() == n &&
      reference->factors.cols() == num_potential_factors(order) &&
      qm::is_small_change(max_difference(P, reference->P),
                          max_difference(P, m_backend_last_density)) &&
      reference->points == points;

  // from here with the columns density, gradient and kinetic energy density
  Mat rho(nspin * n, num_potential_factors(order));
  const Mat dP = change ? Mat(P - reference->P) : P;
  for (int s = 0; s < nspin; s++) {
    const auto rho_s =
        backend->grid_density(points, dP.middleRows(s * nbf, nbf), order,
                              threshold, change);
    if (!rho_s)
      return std::nullopt;
    rho.middleRows(s * n, n) = *rho_s;
  }
  if (change)
    rho += reference->rho;

  Mat factors = Mat::Zero(rho.rows(), rho.cols());
  struct Sums {
    double energy{0}, alpha{0}, beta{0};
  };
  occ::parallel::thread_local_storage<Sums> sums([] { return Sums{}; });
  occ::parallel::parallel_for(size_t(0), leaves.num_leaves(), [&](size_t i) {
    const auto &leaf = leaves.leaves()[i];
    const Eigen::Index m = leaf.count;
    if (m == 0)
      return;
    // evaluate_points also takes the Laplacian, which no functional here needs
    Mat r = Mat::Zero(nspin * m, occ::density::num_components(order)), c;
    for (int s = 0; s < nspin; s++) {
      const auto from = rho.middleRows(s * n + leaf.offset, m);
      auto to = r.middleRows(s * m, m);
      to.leftCols(std::min<Eigen::Index>(4, from.cols())) =
          from.leftCols(std::min<Eigen::Index>(4, from.cols()));
      if constexpr (order > 1)
        to.col(5) = from.col(4);
    }
    auto &sum = sums.local();
    if (kernels::evaluate_points<order, kind>(
            r, weights.segment(leaf.offset, m), funcs, m_density_threshold, c,
            sum.energy, sum.alpha, sum.beta))
      for (int s = 0; s < nspin; s++)
        factors.middleRows(s * n + leaf.offset, m) = c.middleRows(s * m, m);
  });
  Sums total;
  for (const auto &s : sums) {
    total.energy += s.energy;
    total.alpha += s.alpha;
    total.beta += s.beta;
  }

  const Mat dc = change ? Mat(factors - reference->factors) : factors;
  Mat V(P.rows(), nbf);
  for (int s = 0; s < nspin; s++) {
    const auto V_s = backend->grid_potential(points, dc.middleRows(s * n, n),
                                             threshold, change);
    if (!V_s)
      return std::nullopt;
    V.middleRows(s * nbf, nbf) = *V_s;
  }
  if (change)
    V += reference->V;
  else
    m_backend_reference = std::make_shared<BackendReference>(
        BackendReference{points, P, std::move(rho), std::move(factors), V});

  m_backend_last_density = P;
  m_exc_dft = total.energy;
  occ::log::debug("Total density: alpha = {} beta = {}", total.alpha,
                  total.beta);
  return V;
}

#define INSTANTIATE(order, kind)                                               \
  template std::optional<Mat>                                                  \
  DFT::vxc_on_backend<order, SpinorbitalKind::kind>(                           \
      const Mat &, const occ::numint::MolecularGridPoints &,                   \
      const std::vector<DensityFunctional> &);
INSTANTIATE(0, Restricted)
INSTANTIATE(1, Restricted)
INSTANTIATE(2, Restricted)
INSTANTIATE(0, Unrestricted)
INSTANTIATE(1, Unrestricted)
INSTANTIATE(2, Unrestricted)
#undef INSTANTIATE

} // namespace occ::dft
