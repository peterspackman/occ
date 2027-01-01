#include <occ/dft/xc_potential_matrix.h>

namespace occ::dft {
using occ::qm::SpinorbitalKind;
namespace block = occ::qm::block;

template <SpinorbitalKind kind, int derivative_order>
Mat potential_factors(const DensityFunctional::Result &res, MatConstRef rho,
                      double &energy) {
  constexpr int nspin = kind == SpinorbitalKind::Unrestricted ? 2 : 1;
  const Eigen::Index npt = res.npts;
  auto spin = [npt](auto &&m, int s) { return m.middleRows(s * npt, npt); };
  Mat c(nspin * npt, num_potential_factors(derivative_order));
  for (int s = 0; s < nspin; s++) {
    auto cs = spin(c, s);
    energy += res.exc.dot(spin(rho, s).col(0));
    cs.col(0) = 0.5 * res.vrho.col(s);
    if constexpr (derivative_order > 0) {
      // vsigma is for aa, ab and bb: 2 for equal spins, 1 for different ones
      cs.template middleCols<3>(1) =
          spin(rho, s).template middleCols<3>(1).array().colwise() *
          (2 * res.vsigma.col(2 * s).array());
      if constexpr (nspin == 2)
        cs.template middleCols<3>(1).array() +=
            spin(rho, 1 - s).template middleCols<3>(1).array().colwise() *
            res.vsigma.col(1).array();
    }
    // half of the symmetric term with vtau / 2
    if constexpr (derivative_order > 1)
      cs.col(4) = 0.25 * res.vtau.col(s);
  }
  return c;
}

template <int derivative_order>
void potential_half(const occ::gto::GTOValues &gv, MatConstRef c, MatRef H) {
  const Eigen::Index npt = gv.phi.rows(), nbf = gv.phi.cols();
  Mat X(npt, nbf);
  for (Eigen::Index mu = 0; mu < nbf; mu++) {
    double *x = X.col(mu).data();
    const double *p = gv.phi.col(mu).data(), *c0 = c.col(0).data();
    if constexpr (derivative_order == 0) {
      for (Eigen::Index g = 0; g < npt; g++)
        x[g] = p[g] * c0[g];
    } else {
      const double *px = gv.phi_x.col(mu).data(), *cx = c.col(1).data();
      const double *py = gv.phi_y.col(mu).data(), *cy = c.col(2).data();
      const double *pz = gv.phi_z.col(mu).data(), *cz = c.col(3).data();
      for (Eigen::Index g = 0; g < npt; g++)
        x[g] = p[g] * c0[g] + px[g] * cx[g] + py[g] * cy[g] + pz[g] * cz[g];
    }
  }
  H.noalias() = gv.phi.transpose() * X;
  if constexpr (derivative_order > 1) {
    for (const Mat *phi : {&gv.phi_x, &gv.phi_y, &gv.phi_z}) {
      X = phi->array().colwise() * c.col(4).array();
      H.noalias() += phi->transpose() * X;
    }
  }
}

#define INSTANTIATE(order)                                                     \
  template Mat potential_factors<SpinorbitalKind::Restricted, order>(          \
      const DensityFunctional::Result &, MatConstRef, double &);               \
  template Mat potential_factors<SpinorbitalKind::Unrestricted, order>(        \
      const DensityFunctional::Result &, MatConstRef, double &);               \
  template void potential_half<order>(const occ::gto::GTOValues &,             \
                                      MatConstRef, MatRef);
INSTANTIATE(0)
INSTANTIATE(1)
INSTANTIATE(2)
#undef INSTANTIATE

} // namespace occ::dft
