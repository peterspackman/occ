#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <occ/dma/stockholder.h>
#include <occ/dma/spherical_atom.h>
#include <Eigen/Geometry>
#include <limits>
#include <cmath>
#include <numbers>

using occ::Mat;
using occ::Mat3;
using occ::Vec;
using occ::Vec3;
using Catch::Matchers::WithinAbs;

// The shape shift expands the isodensity radius in real spherical harmonics
// through l = 4 and rotates the *direction* into the body frame to evaluate it.
// Both halves are silent if wrong: a bad normalisation or a swapped (l,m) just
// gives a plausible-looking but incorrect angular dependence.

TEST_CASE("real spherical harmonics are orthonormal through l = 4",
          "[stockholder][shape]") {
  // Products of l <= 4 harmonics are degree-8 polynomials in the direction
  // cosines, so 8-point Gauss-Legendre in z x 20 uniform in phi is exact.
  const double zg[8] = {-0.9602898564975363, -0.7966664774136267,
                        -0.5255324099163290, -0.1834346424956498,
                        0.1834346424956498,  0.5255324099163290,
                        0.7966664774136267,  0.9602898564975363};
  const double wg[8] = {0.1012285362903763, 0.2223810344533745,
                        0.3137066458778873, 0.3626837833783620,
                        0.3626837833783620, 0.3137066458778873,
                        0.2223810344533745, 0.1012285362903763};
  constexpr int NP = 20;
  constexpr double pi = std::numbers::pi_v<double>;
  Mat gram = Mat::Zero(occ::dma::kNumShapeChannels, occ::dma::kNumShapeChannels);
  for (int i = 0; i < 8; i++) {
    const double s = std::sqrt(1.0 - zg[i] * zg[i]);
    for (int j = 0; j < NP; j++) {
      const double phi = 2.0 * pi * j / NP;
      Vec3 u(s * std::cos(phi), s * std::sin(phi), zg[i]);
      double y[occ::dma::kNumShapeChannels];
      occ::dma::real_spherical_harmonics(u, y);
      Eigen::Map<const Vec> yv(y, occ::dma::kNumShapeChannels);
      gram += (wg[i] * (2.0 * pi / NP)) * yv * yv.transpose();
    }
  }
  const Mat err = gram - Mat::Identity(occ::dma::kNumShapeChannels,
                                       occ::dma::kNumShapeChannels);
  REQUIRE(err.cwiseAbs().maxCoeff() < 1e-12);
}

TEST_CASE("the l <= 2 prefix matches the standalone l = 2 expressions",
          "[stockholder][shape]") {
  // shape_channels is built from the first 9 entries, so the two orderings must
  // not drift apart.
  const Vec3 u = Vec3(0.3, -0.5, 0.81).normalized();
  double y[occ::dma::kNumShapeChannels];
  occ::dma::real_spherical_harmonics(u, y);
  constexpr double pi = std::numbers::pi_v<double>;
  const double x = u.x(), w = u.y(), z = u.z();
  CHECK_THAT(y[0], WithinAbs(0.5 * std::sqrt(1.0 / pi), 1e-14));
  CHECK_THAT(y[1], WithinAbs(std::sqrt(3.0 / (4.0 * pi)) * w, 1e-14));
  CHECK_THAT(y[2], WithinAbs(std::sqrt(3.0 / (4.0 * pi)) * z, 1e-14));
  CHECK_THAT(y[3], WithinAbs(std::sqrt(3.0 / (4.0 * pi)) * x, 1e-14));
  CHECK_THAT(y[6], WithinAbs(0.25 * std::sqrt(5.0 / pi) * (3 * z * z - 1), 1e-14));
  CHECK_THAT(y[8],
             WithinAbs(0.25 * std::sqrt(15.0 / pi) * (x * x - w * w), 1e-14));
}

TEST_CASE("wall_shift rotates the probe direction into the body frame",
          "[stockholder][shape]") {
  // A monomer built by occ has rotation = I and body-frame coefficients; a
  // rigidly rotated copy must report the SAME shift along the correspondingly
  // rotated direction. Getting rotation vs rotation.transpose() backwards
  // survives every scalar check and silently mirrors the sigma-hole.
  occ::dma::StockholderAtoms h;
  h.shape_shift = Mat::Zero(occ::dma::kNumShapeChannels, 1);
  h.shape_shift(2, 0) = 1.0; // pure Y(1,0), i.e. a shift along body +z
  h.rotation = Mat3::Identity();

  const Vec3 zhat(0, 0, 1);
  const double d0 = occ::dma::wall_shift(h, 0, zhat);
  REQUIRE(d0 > 0.0);
  CHECK_THAT(occ::dma::wall_shift(h, 0, -zhat), WithinAbs(-d0, 1e-12));
  CHECK_THAT(occ::dma::wall_shift(h, 0, Vec3(1, 0, 0)), WithinAbs(0.0, 1e-12));

  // Rotate the monomer by 90 degrees about y: body +z now points along lab +x.
  Mat3 rot;
  rot << 0, 0, 1, 0, 1, 0, -1, 0, 0;
  occ::dma::StockholderAtoms r = h;
  r.rotation = rot;
  CHECK_THAT(occ::dma::wall_shift(r, 0, Vec3(1, 0, 0)), WithinAbs(d0, 1e-12));
  CHECK_THAT(occ::dma::wall_shift(r, 0, zhat), WithinAbs(0.0, 1e-12));
}

TEST_CASE("a monomer with no shape data reports no shift", "[stockholder][shape]") {
  occ::dma::StockholderAtoms h;
  CHECK_THAT(occ::dma::wall_shift(h, 0, Vec3(0, 0, 1)), WithinAbs(0.0, 1e-14));
}

// ---------------------------------------------------------------------------
// Rigid-body motion of a molecule's stockholder atoms.
// ---------------------------------------------------------------------------

namespace {

// A hydrogenic-ish spherical atom: rho(r) = (zeta^3/pi) exp(-2 zeta r), scaled
// to hold `n_electrons`. Tabulated on the geometric grid SphericalAtom expects.
occ::dma::SphericalAtom make_atom(double z, double n_electrons, double zeta) {
  constexpr int npt = 400;
  constexpr double r0 = 1e-3, r1 = 25.0;
  occ::Vec radii(npt), rho(npt);
  const double lg = std::log(r1 / r0) / (npt - 1);
  const double norm = n_electrons * zeta * zeta * zeta / std::numbers::pi_v<double>;
  for (int i = 0; i < npt; i++) {
    radii(i) = r0 * std::exp(lg * i);
    rho(i) = norm * std::exp(-2.0 * zeta * radii(i));
  }
  return occ::dma::SphericalAtom(z, radii, rho);
}

// A synthetic monomer with every field populated with
// something asymmetric, so that a dropped or mis-applied rotation shows up.
occ::dma::StockholderAtoms make_monomer(const occ::Mat3N &positions, double seed) {
  using occ::dma::StockholderAtoms;
  const int n = static_cast<int>(positions.cols());
  StockholderAtoms h;
  h.positions = positions;
  h.atomic_numbers = occ::IVec(n);
  h.nuclear_charges = occ::Vec(n);
  h.charges = occ::Vec(n);
  h.second_moments = occ::Vec(n);
  std::vector<occ::dma::SphericalAtom> atoms;
  for (int a = 0; a < n; a++) {
    const double z = (a % 2 == 0) ? 8.0 : 1.0;
    const double q = (a % 2 == 0) ? -0.4 + 0.05 * seed : 0.2 - 0.02 * seed;
    h.atomic_numbers(a) = static_cast<int>(z);
    h.nuclear_charges(a) = z;
    h.charges(a) = q;
    h.second_moments(a) = 0.3 + 0.1 * a + 0.05 * seed;
    atoms.push_back(make_atom(z, z - q, (a % 2 == 0) ? 1.9 : 1.1));
  }
  h.atoms.mutable_ref() = std::move(atoms);

  // Aspherical remainder: Stone multipoles (body frame) plus the Cartesian
  // dipole/quadrupole the direct Gauss-field terms use (lab frame).
  h.multipoles.assign(n, occ::dma::Mult(2));
  for (int a = 0; a < n; a++) {
    for (int c = 0; c < 9; c++)
      h.multipoles[a].q(c) = 0.01 * std::sin(1.7 * c + 0.9 * a + seed);
    h.multipoles[a].q(0) = 0.0; // monopole lives in `charges`
    occ::Vec3 d(0.05 * std::cos(a + seed), -0.03 * std::sin(2.0 * a + seed),
                0.04 * std::cos(3.0 * a - seed));
    h.dipoles.push_back(d);
    occ::Mat3 qd;
    qd << 0.10, 0.03, -0.02, 0.03, -0.06, 0.05, -0.02, 0.05, -0.04;
    qd *= (1.0 + 0.1 * a + 0.05 * seed);
    qd -= (qd.trace() / 3.0) * occ::Mat3::Identity(); // traceless
    h.quadrupoles.push_back(qd);
  }

  // Angular data, both the l <= 2 channels and the l <= 4 shape shift. Body frame: carried unrotated, consumed via `rotation`.
  constexpr int nrad = 60;
  h.channel_radii = occ::Vec(nrad);
  for (int i = 0; i < nrad; i++)
    h.channel_radii(i) = 0.2 + 0.08 * i;
  for (int a = 0; a < n; a++) {
    occ::Mat ch(9, nrad);
    for (int c = 0; c < 9; c++)
      for (int i = 0; i < nrad; i++)
        ch(c, i) = (c == 0 ? 1.0 : 0.08 * std::sin(0.7 * c + 0.5 * a + seed)) *
                   std::exp(-1.4 * h.channel_radii(i));
    h.shape_channels.push_back(ch);
  }
  h.shape_shift = occ::Mat::Zero(occ::dma::kNumShapeChannels, n);
  for (int a = 0; a < n; a++)
    for (int c = 1; c < occ::dma::kNumShapeChannels; c++) // l = 0 is exactly zero
      h.shape_shift(c, a) = 0.05 * std::sin(0.6 * c + 1.3 * a + seed);
  return h;
}

occ::Mat3 rotation_zyz(double a, double b, double c) {
  return (Eigen::AngleAxis<double>(a, occ::Vec3::UnitZ()) *
          Eigen::AngleAxis<double>(b, occ::Vec3::UnitY()) *
          Eigen::AngleAxis<double>(c, occ::Vec3::UnitZ()))
      .toRotationMatrix();
}

} // namespace

TEST_CASE("composing two rigid-body motions matches applying the product",
          "[stockholder][invariance]") {
  // `transformed` composes as out.rotation = R * this->rotation, so a monomer
  // placed in two steps must land where one step would put it. 
  occ::Mat3N pa(3, 2);
  pa << 0.0, 1.4, 0.0, 0.2, 0.0, -0.3;
  const auto a = make_monomer(pa, 0.5);

  const occ::Mat3 R1 = rotation_zyz(0.4, 1.1, -0.8);
  const occ::Mat3 R2 = rotation_zyz(-2.2, 0.6, 1.9);
  const occ::Vec3 t1(1.0, -2.0, 0.5), t2(-0.7, 0.3, 4.1);

  const auto twice = a.transformed(R1, t1).transformed(R2, t2);
  const auto once = a.transformed(R2 * R1, R2 * t1 + t2);

  CHECK_THAT((twice.positions - once.positions).cwiseAbs().maxCoeff(),
             WithinAbs(0.0, 1e-12));
  CHECK_THAT((twice.rotation - once.rotation).cwiseAbs().maxCoeff(),
             WithinAbs(0.0, 1e-12));
  for (size_t i = 0; i < twice.dipoles.size(); i++)
    CHECK_THAT((twice.dipoles[i] - once.dipoles[i]).cwiseAbs().maxCoeff(),
               WithinAbs(0.0, 1e-12));
  for (size_t i = 0; i < twice.quadrupoles.size(); i++)
    CHECK_THAT((twice.quadrupoles[i] - once.quadrupoles[i]).cwiseAbs().maxCoeff(),
               WithinAbs(0.0, 1e-12));
}

// ---------------------------------------------------------------------------
// Physical limits and invariants of the individual terms.
// ---------------------------------------------------------------------------

TEST_CASE("the spherical pair energy reaches q_a q_b / R", "[stockholder][limits]") {
  // spherical_atom.h warns that mishandling a *charged* atom's asymptote
  // (V -> q/r, G growing linearly) silently destroys this limit, and nothing
  // checked it. Free atoms are neutral; Hirshfeld/ISA atoms are not.
  //
  // The charges come from the atom itself: a tabulated density integrates to
  // its nominal electron count only to quadrature accuracy, and the limit under
  // test is the asymptote's, not the grid's.
  const auto anion = make_atom(8.0, 8.5, 1.9);
  const auto cation = make_atom(1.0, 0.7, 1.1);
  const double qq = anion.net_charge() * cation.net_charge();
  REQUIRE(qq < 0.0); // genuinely opposite charges

  for (double R : {30.0, 60.0, 120.0})
    CHECK_THAT(occ::dma::spherical_pair_energy(anion, cation, R),
               WithinAbs(qq / R, 1e-9));

  // At contact the point-charge form is badly wrong -- penetration is the whole
  // reason this term is tabulated rather than evaluated as q_a q_b / R.
  CHECK(std::abs(occ::dma::spherical_pair_energy(anion, cation, 2.0) - qq / 2.0) > 0.05);
}

TEST_CASE("the density overlap is positive and decays", "[stockholder][limits]") {
  const auto a = make_atom(8.0, 8.4, 1.9);
  const auto b = make_atom(1.0, 0.8, 1.1);
  double previous = std::numeric_limits<double>::max();
  for (double R = 1.0; R < 9.0; R += 0.5) {
    const double overlap = occ::dma::density_overlap(a, b, R);
    CHECK(overlap > 0.0);
    CHECK(overlap < previous);
    previous = overlap;
  }
  // symmetric in the pair
  CHECK_THAT(occ::dma::density_overlap(b, a, 3.0),
             WithinAbs(occ::dma::density_overlap(a, b, 3.0), 1e-12));
}

TEST_CASE("renormalize_charges pins every atomic monopole", "[stockholder][charges]") {
  occ::Mat3N pa(3, 3);
  pa << 0.0, 1.81, -0.45, 0.0, 0.0, 1.75, 0.0, 0.30, -0.20;
  auto h = make_monomer(pa, 0.0);

  occ::Vec target(3);
  target << -0.62, 0.31, 0.31; // a neutral monomer
  h.renormalize_charges(target);

  for (int a = 0; a < 3; a++) {
    CHECK_THAT(h.charges(a), WithinAbs(target(a), 1e-12));
    // The spherical density carries the charge...
    CHECK_THAT(h.atoms[a].net_charge(), WithinAbs(target(a), 1e-8));
    // ...and the aspherical remainder must not add another monopole on top.
    CHECK_THAT(h.multipoles[a].q(0), WithinAbs(0.0, 1e-14));
  }
  CHECK_THAT(h.charges.sum(), WithinAbs(0.0, 1e-12));
}

TEST_CASE("renormalize_total_charge keeps the partition's own pattern",
          "[stockholder][charges]") {
  // The ISA path has no external per-atom reference, so it may only share the
  // grid leak out equally: relative differences between atoms must survive.
  occ::Mat3N pa(3, 3);
  pa << 0.0, 1.81, -0.45, 0.0, 0.0, 1.75, 0.0, 0.30, -0.20;
  auto h = make_monomer(pa, 0.0);
  const occ::Vec before = h.charges;

  h.renormalize_total_charge(0.0);

  CHECK_THAT(h.charges.sum(), WithinAbs(0.0, 1e-12));
  const occ::Vec shift = h.charges - before;
  for (int a = 1; a < 3; a++)
    CHECK_THAT(shift(a), WithinAbs(shift(0), 1e-12)); // equal share, not rescale
}

TEST_CASE("SphericalAtom reproduces its own radial samples", "[stockholder][radial]") {
  // The radial tables are sampled cubically in log r, which is only valid if
  // the bracket is exact: locate() carries a correction because rounding in the
  // log can put the index one cell off, and a cubic asked to extrapolate one
  // cell is much worse than a linear one. Interpolating at the nodes is the
  // cheap way to catch that -- it is the identity there whatever the order.
  constexpr int npt = 400;
  constexpr double r0 = 1e-4, r1 = 20.0;
  occ::Vec radii(npt), rho(npt);
  const double lg = std::log(r1 / r0) / (npt - 1);
  for (int i = 0; i < npt; i++) {
    radii(i) = r0 * std::exp(lg * i);
    // Two decaying shells, so the profile is not a single exponential.
    rho(i) = 3.0 * std::exp(-6.0 * radii(i)) + 0.4 * std::exp(-1.3 * radii(i));
  }
  const occ::dma::SphericalAtom a(9.0, radii, rho);

  for (int i = 0; i < npt; i++) {
    CAPTURE(i, radii(i));
    REQUIRE_THAT(a.rho(radii(i)), WithinAbs(rho(i), 1e-10));
  }

  // Between nodes a monotone profile must stay inside its bracket: the wall and
  // the isodensity radius that sets the anisotropy are both read off this, and
  // an overshoot there moves a contact distance.
  for (int i = 1; i < npt - 2; i++) {
    const double r = std::sqrt(radii(i) * radii(i + 1)); // mid-cell in log r
    const double lo = std::min(rho(i), rho(i + 1)), hi = std::max(rho(i), rho(i + 1));
    CAPTURE(i, r, lo, hi);
    const double v = a.rho(r);
    REQUIRE(v >= lo - 1e-12 * hi);
    REQUIRE(v <= hi + 1e-12 * hi);
  }

  // The enclosed count and potential must agree with the density they came from.
  CHECK_THAT(a.enclosed_electrons(r1), WithinAbs(a.num_electrons(), 1e-12));
  CHECK_THAT(a.potential(15.0), WithinAbs(a.net_charge() / 15.0, 1e-3));
}
