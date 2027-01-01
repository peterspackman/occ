// Every quantity an integral backend can compute, against the built-in
// kernels at the same density.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fmt/core.h>
#include <occ/core/linear_algebra.h>
#include <occ/qm/hf.h>
#include <occ/qm/integral_backend.h>
#include <occ/qm/integral_engine_df.h>
#include <occ/qm/scf.h>
#include <occ/qm/seminumerical_exchange.h>

using namespace occ;
using namespace occ::qm;
using occ::gto::AOBasis;

namespace {

/// The library for engines constructed in a scope.
class UsingLibrary {
public:
  explicit UsingLibrary(IntegralLibrary library)
      : m_previous(integral_library()) {
    set_integral_library(library);
  }
  ~UsingLibrary() { set_integral_library(m_previous); }

private:
  IntegralLibrary m_previous;
};

template <typename A, typename B>
void same(const char *what, const A &a, const B &b, double tolerance) {
  INFO(what);
  REQUIRE(a.rows() == b.rows());
  REQUIRE(a.cols() == b.cols());
  const double error = (a - b).cwiseAbs().maxCoeff();
  INFO("largest difference " << error << ", largest element "
                             << b.cwiseAbs().maxCoeff());
  CHECK(error < tolerance);
}

void same(const char *what, const MatList &a, const MatList &b,
          double tolerance) {
  INFO(what);
  REQUIRE(a.size() == b.size());
  for (size_t k = 0; k < a.size(); k++) {
    INFO("matrix " << k);
    same(what, a[k], b[k], tolerance);
  }
}

struct Case {
  const char *name, *basis, *aux;
  std::vector<core::Atom> atoms;
  SpinorbitalKind kind;
  bool spherical;
};

const std::vector<core::Atom> water{{8, -1.32695761, -0.10593856, 0.01878821},
                                    {1, -1.93166418, 1.60017351, -0.02171049},
                                    {1, 0.48664409, 0.07959806, 0.00986248}};
const std::vector<core::Atom> hydroxyl{{8, 0.1, 0.2, -0.1},
                                       {1, 0.3, 0.4, 1.7}};
const std::vector<core::Atom> hydrogen_iodide{{53, 0.0, 0.1, 0.0},
                                              {1, 0.2, 0.0, 3.0}};
constexpr auto R = SpinorbitalKind::Restricted;
constexpr auto U = SpinorbitalKind::Unrestricted;

MolecularOrbitals converged(const Case &c, const AOBasis &basis) {
  UsingLibrary libcint(IntegralLibrary::Libcint);
  HartreeFock hf(basis);
  SCF<HartreeFock> scf(hf, c.kind);
  if (c.kind == U)
    scf.set_charge_multiplicity(0, 2);
  scf.compute_scf_energy();
  return scf.wavefunction().mo;
}

/// Symmetric matrices that are not densities, as in response equations.
MatList perturbed(const MolecularOrbitals &mo, Eigen::Index n) {
  MatList D;
  for (int k = 0; k < 3; k++) {
    Mat X(n, n);
    for (Eigen::Index i = 0; i < X.size(); i++)
      X.data()[i] = 0.1 * std::sin(1.0 + 7.0 * i + k);
    D.push_back(X + X.transpose());
  }
  return D;
}

} // namespace

TEST_CASE("Integral libraries by name", "[integral_backend]") {
  CHECK(integral_library_from_name("libcint") == IntegralLibrary::Libcint);
  CHECK(integral_library_from_name("emint") == IntegralLibrary::Emint);
  CHECK(integral_library_from_name("emint-gpu") == IntegralLibrary::EmintGPU);
  CHECK_THROWS(integral_library_from_name("Emint"));
#ifndef OCC_HAVE_EMINT
  CHECK_THROWS(set_integral_library(IntegralLibrary::Emint));
#endif
}

#ifdef OCC_HAVE_EMINT

// What a backend lacks is silently left to OCC's own code, so results cannot
// show that something went missing.
TEST_CASE("The emint backend provides what it should", "[integral_backend]") {
  const bool gpu = integral_library() == IntegralLibrary::EmintGPU;
  const UsingLibrary use(gpu ? IntegralLibrary::EmintGPU
                             : IntegralLibrary::Emint);
  const std::vector<occ::core::Atom> atoms{
      {8, -1.32695761, -0.10593856, 0.01878821},
      {1, -1.93166418, 1.60017351, -0.02171049},
      {1, 0.48664409, 0.07959806, 0.00986248}};
  auto basis = occ::gto::AOBasis::load(atoms, "def2-qzvp");
  basis.set_pure(true);
  const IntegralEngine engine(basis);
  const IntegralBackend *backend = engine.backend();
  REQUIRE(backend);
  const Eigen::Index n = basis.nbf();
  const Mat C = Mat::Identity(n, 2), P = C * C.transpose();
  const occ::Mat3N points = occ::Mat3N::Random(3, 50);
  const occ::Vec weights = occ::Vec::Ones(50);
  const TwoElectronOperator coulomb;

  CHECK(backend->one_electron_gradient(P, P));
  CHECK(backend->one_electron_hessian(P, P));
  CHECK(backend->one_electron_derivatives());
  CHECK(backend->coulomb_exchange({P}, true, true, coulomb));
  CHECK(backend->jk_gradient({P, {P}, 1.0, 1.0}, coulomb));
  CHECK(backend->jk_hessian({P, {P}, 1.0, 1.0}, coulomb));
  CHECK(backend->jk_derivatives(P, true, true, coulomb));
  CHECK(backend->seminumerical_exchange(points, weights, {P}, coulomb, false,
                                        0.0));

  const auto fitted =
      backend->fitted(occ::gto::AOBasis::load(atoms, "def2-universal-jkfit"));
  REQUIRE(fitted);
  CHECK(fitted->coulomb({P}, {}));
  CHECK(fitted->exchange({C}, {}));
  CHECK(fitted->exchange_response(C, {C}, true, {}));
  CHECK(fitted->coulomb_gradient(P, {}));
  CHECK(fitted->coulomb_hessian(P, {}));
  CHECK(fitted->coulomb_derivatives(P, {}));
  CHECK(fitted->exchange_gradient({C}, 1.0, {}));
  CHECK(fitted->exchange_hessian({C}, 1.0, {}));
  CHECK(fitted->exchange_derivatives(C, {}));

  // emint has these only for GPUs
  const Mat factors = Mat::Zero(50, 1), kernel = Mat::Zero(50, 1),
            slopes = Mat::Zero(50, 9);
  const double threshold = 1e-10;
  CHECK(bool(backend->seminumerical_exchange_gradient(
            points, weights, std::vector<int>(50, 0), {P}, coulomb)) == gpu);
  CHECK(bool(backend->grid_density(points, P, 0, threshold, false)) == gpu);
  CHECK(bool(backend->grid_potential(points, factors, threshold, false)) ==
        gpu);
  CHECK(bool(backend->grid_response(points, kernel, 0, 1, {P}, threshold,
                                    0.0)) == gpu);
  CHECK(bool(backend->grid_gradient(points, factors, P, threshold, true)) ==
        gpu);
  CHECK(bool(backend->grid_moving({points, 0, 0, factors, kernel, slopes}, C,
                                  {2}, threshold, false)) == gpu);
}

TEST_CASE("Integral backends agree with the built-in kernels",
          "[integral_backend]") {
  auto library = IntegralLibrary::Emint;
  // The GPU is tested on request, as it may be absent.
  if (integral_library() == IntegralLibrary::EmintGPU)
    library = IntegralLibrary::EmintGPU;
  const Case c = GENERATE(
      Case{"water", "def2-tzvp", "def2-universal-jkfit", water, R, true},
      Case{"water, Cartesian", "6-31g(d,p)", "def2-universal-jkfit", water, R,
           false},
      Case{"hydroxyl", "def2-svp", "def2-universal-jkfit", hydroxyl, U, true},
      Case{"hydrogen iodide, ECP", "def2-svp", "def2-universal-jkfit",
           hydrogen_iodide, R, true});
  INFO(c.name);
  auto basis = AOBasis::load(c.atoms, c.basis);
  basis.set_pure(c.spherical);
  auto aux = AOBasis::load(c.atoms, c.aux);
  aux.set_pure(c.spherical);
  const auto mo = converged(c, basis);
  const Mat P = mo.total_density_matrix();

  const auto engine = [&](IntegralLibrary l) {
    UsingLibrary u(l);
    return IntegralEngine(basis);
  };
  auto reference = engine(IntegralLibrary::Libcint), other = engine(library);
  REQUIRE_FALSE(reference.backend());
  REQUIRE(other.backend());
  const double omega = GENERATE(0.0, 0.3);
  CAPTURE(omega);

  SECTION("one electron") {
    if (omega != 0.0)
      return;
    using Op = cint::Operator;
    for (auto op : {Op::overlap, Op::kinetic, Op::nuclear, Op::coulomb})
      same("matrix", other.one_electron_operator(op),
           reference.one_electron_operator(op), 1e-10);
    same("gradient", other.one_electron_gradient(P, P),
         reference.one_electron_gradient(P, P), 1e-8);
    same("Hessian", other.one_electron_hessian(P, P),
         reference.one_electron_hessian(P, P), 1e-7);
    MatList S, H, S_ref, H_ref;
    other.one_electron_derivative_matrices(S, H);
    reference.one_electron_derivative_matrices(S_ref, H_ref);
    same("dS", S, S_ref, 1e-9);
    same("dH", H, H_ref, 1e-8);
    if (basis.have_ecps()) {
      same("ECP", other.effective_core_potential(),
           reference.effective_core_potential(), 1e-9);
      same("ECP gradient", other.effective_core_potential_gradient(P),
           reference.effective_core_potential_gradient(P), 1e-8);
      same("ECP Hessian", other.effective_core_potential_hessian(P),
           reference.effective_core_potential_hessian(P), 1e-7);
    }
  }

  SECTION("four centres") {
    reference.set_range_separated_omega(omega);
    other.set_range_separated_omega(omega);
    const Mat schwarz = reference.schwarz();
    const auto jk = other.coulomb_and_exchange(mo.kind, mo, schwarz);
    const auto jk_ref = reference.coulomb_and_exchange(mo.kind, mo, schwarz);
    same("J", jk.J, jk_ref.J, 1e-9);
    same("K", jk.K, jk_ref.K, 1e-9);
    same("J alone", other.coulomb(mo.kind, mo, schwarz), jk_ref.J, 1e-9);
    same("J - K", other.fock_operator(mo.kind, mo, schwarz),
         jk_ref.J - jk_ref.K, 1e-9);
    const auto D = perturbed(mo, basis.nbf());
    for (const auto &[jf, kf] : {std::pair{1.0, 0.3}, {1.0, 0.0}, {0.0, 1.0}}) {
      CAPTURE(jf, kf);
      same("response", other.coulomb_exchange_response(D, jf, kf, schwarz, 1),
           reference.coulomb_exchange_response(D, jf, kf, schwarz, 1), 1e-8);
      same("gradient", other.jk_gradient(mo, jf, kf, schwarz),
           reference.jk_gradient(mo, jf, kf, schwarz), 1e-8);
      same("Hessian", other.jk_hessian(mo, jf, kf, schwarz),
           reference.jk_hessian(mo, jf, kf, schwarz), 1e-7);
      same("derivatives", other.jk_derivative_fock(mo, jf, kf, schwarz),
           reference.jk_derivative_fock(mo, jf, kf, schwarz), 1e-8);
    }
  }

  SECTION("density fitting") {
    const auto engine = [&](IntegralLibrary l) {
      UsingLibrary u(l);
      IntegralEngineDF e(basis.atoms(), basis.shells(), aux.shells());
      e.set_range_separated_omega(omega);
      return e;
    };
    auto reference = engine(IntegralLibrary::Libcint), other = engine(library);
    for (auto policy : {IntegralEngineDF::Choose, IntegralEngineDF::Direct,
                        IntegralEngineDF::Stored}) {
      other.set_integral_policy(policy);
      same("K", other.exchange(mo), reference.exchange(mo), 1e-8);
      if (omega == 0.0) // otherwise only K is used
        same("J", other.coulomb(mo), reference.coulomb(mo), 1e-8);
    }
    same("K Hessian", other.exchange_hessian(mo),
         reference.exchange_hessian(mo), 1e-6);
    same("dK", other.exchange_derivative_fock(mo),
         reference.exchange_derivative_fock(mo), 1e-7);
    same("dK C", other.exchange_derivative_fock_occ(mo),
         reference.exchange_derivative_fock_occ(mo), 1e-7);
    if (mo.kind == R) {
      const Mat C = mo.Cocc;
      MatList X;
      for (const auto &d : perturbed(mo, basis.nbf()))
        X.push_back(d * C);
      for (auto policy : {IntegralEngineDF::Direct, IntegralEngineDF::Stored}) {
        other.set_integral_policy(policy);
        same("K response", other.exchange_response(C, X),
             reference.exchange_response(C, X), 1e-7);
        same("K C response", other.exchange_response_occ(C, X),
             reference.exchange_response_occ(C, X), 1e-7);
      }
    }
    same("K gradient", other.exchange_gradient(mo),
         reference.exchange_gradient(mo), 1e-8);
    if (omega == 0.0) {
      const auto D = perturbed(mo, basis.nbf());
      same("J response", other.coulomb_response(D),
           reference.coulomb_response(D), 1e-7);
      same("J gradient", other.coulomb_gradient(mo),
           reference.coulomb_gradient(mo), 1e-8);
      same("J Hessian", other.coulomb_hessian(mo),
           reference.coulomb_hessian(mo), 1e-7);
      same("dJ", other.coulomb_derivative_fock(mo),
           reference.coulomb_derivative_fock(mo), 1e-8);
    }
  }

  SECTION("seminumerical exchange") {
    const auto engine = [&](IntegralLibrary l) {
      UsingLibrary u(l);
      auto e = std::make_unique<cosx::SemiNumericalExchange>(
          basis, numint::GridSettings::for_cosx(numint::COSXGridLevel::Grid1));
      e->set_use_esp(true);
      cosx::Settings settings;
      settings.f_threshold = 1e-11;
      e->set_settings(settings);
      return e;
    };
    const auto reference = engine(IntegralLibrary::Libcint),
               other = engine(library);
    const double eps = 1e-16;
    same("K", other->compute_K(mo, eps, Mat(), omega),
         reference->compute_K(mo, eps, Mat(), omega), 1e-7);
    if (omega != 0.0)
      same("range-separated K",
           other->compute_K_range_separated(mo, 0.2, 0.8, omega),
           reference->compute_K_range_separated(mo, 0.2, 0.8, omega), 1e-7);
    const auto D = perturbed(mo, basis.nbf());
    same("response", other->compute_K_response(D, omega),
         reference->compute_K_response(D, omega), 1e-7);
    // screening must not break linearity
    MatList small = D;
    for (auto &d : small)
      d *= 1e-8;
    auto K = other->compute_K_response(small, omega);
    for (auto &k : K)
      k *= 1e8;
    same("scaled response", K, other->compute_K_response(D, omega), 1e-9);
    same("gradient", other->compute_K_gradient(mo, omega),
         reference->compute_K_gradient(mo, omega), 1e-9);
  }
}

#endif
