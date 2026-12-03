#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <occ/core/graph_isomorphism.h>
#include <occ/core/linear_assignment.h>
#include <occ/core/units.h>
#include <occ/crystal/crystal.h>
#include <occ/descriptors/packing_rigid_body.h>
#include <occ/descriptors/packing_similarity.h>
#include <occ/io/cifparser.h>
#include <random>

using Catch::Matchers::WithinAbs;
using occ::IVec;
using occ::Mat;
using occ::Mat3N;
using occ::crystal::Crystal;
namespace desc = occ::descriptors;

namespace {

Crystal fixture(const std::string &name) {
  occ::io::CifParser parser;
  auto crystal = parser.parse_crystal_from_file(std::string(OCC_TEST_DATA_DIR) +
                                                "/compack/" + name + ".cif");
  REQUIRE(crystal.has_value());
  return *crystal;
}

// simple cubic argon: 6 neighbours at a, 12 at a sqrt 2, 8 at a sqrt 3
Crystal simple_cubic(double a = 4.0) {
  Mat3N frac = Mat3N::Zero(3, 1);
  IVec nums(1);
  nums << 18;
  return Crystal(occ::crystal::AsymmetricUnit(frac, nums),
                 occ::crystal::SpaceGroup(1), occ::crystal::cubic_cell(a));
}

occ::core::LabelledGraph acetic_acid_graph(const std::vector<int> &order) {
  // C1 C2 O3 O4 H5 H6 H7 H8: methyl C2, carboxyl C1 =O3 -O4-H8
  const std::vector<int> labels{6, 6, 8, 8, 1, 1, 1, 1};
  const std::vector<std::pair<size_t, size_t>> bonds{
      {0, 1}, {0, 2}, {0, 3}, {1, 4}, {1, 5}, {1, 6}, {3, 7}};
  // relabel: new vertex k is old vertex order[k]
  std::vector<int> position(order.size());
  for (size_t k = 0; k < order.size(); k++)
    position[order[k]] = static_cast<int>(k);
  std::vector<int> l(order.size());
  for (size_t k = 0; k < order.size(); k++)
    l[k] = labels[order[k]];
  std::vector<std::pair<size_t, size_t>> b;
  for (auto [i, j] : bonds)
    b.push_back(
        {static_cast<size_t>(position[i]), static_cast<size_t>(position[j])});
  return occ::core::LabelledGraph::from_edges(l, b);
}

} // namespace

TEST_CASE("Assignment finds the optimal permutation", "[packing][assignment]") {
  // the cheapest choice is not the greedy one
  Mat cost(3, 3);
  cost << 1, 2, 3, 2, 4, 6, 3, 6, 2;
  std::vector<int> perm;
  const double total = occ::core::min_cost_assignment(cost, perm);
  std::vector<int> idx{0, 1, 2};
  double best = 1e300;
  do {
    double s = 0;
    for (int i = 0; i < 3; i++)
      s += cost(i, idx[i]);
    best = std::min(best, s);
  } while (std::next_permutation(idx.begin(), idx.end()));
  REQUIRE_THAT(total, WithinAbs(best, 1e-12));
  double check = 0;
  for (int i = 0; i < 3; i++)
    check += cost(i, perm[i]);
  REQUIRE_THAT(check, WithinAbs(total, 1e-12));
}

TEST_CASE("Assignment handles rectangular costs either way round",
          "[packing][assignment]") {
  Mat wide(2, 4);
  wide << 9, 1, 9, 9, 9, 9, 9, 2;
  std::vector<int> perm;
  REQUIRE_THAT(occ::core::min_cost_assignment(wide, perm), WithinAbs(3, 1e-12));
  REQUIRE(perm == std::vector<int>{1, 3});

  Mat tall = wide.transpose();
  REQUIRE_THAT(occ::core::min_cost_assignment(tall, perm), WithinAbs(3, 1e-12));
  REQUIRE(perm == std::vector<int>{-1, 0, -1, 1});
}

TEST_CASE("Graph isomorphism maps a relabelled molecule onto itself",
          "[packing][isomorphism]") {
  const auto a = acetic_acid_graph({0, 1, 2, 3, 4, 5, 6, 7});
  const auto b = acetic_acid_graph({7, 3, 5, 0, 2, 6, 1, 4});
  const auto maps = occ::core::graph_isomorphisms(a, b);
  // the methyl hydrogens permute freely: 3! mappings
  REQUIRE(maps.size() == 6);
  for (const auto &m : maps)
    for (size_t i = 0; i < a.size(); i++) {
      REQUIRE(a.labels[i] == b.labels[m[i]]);
      for (int j : a.neighbours[i])
        REQUIRE(std::binary_search(b.neighbours[m[i]].begin(),
                                   b.neighbours[m[i]].end(), m[j]));
    }
  REQUIRE(occ::core::graph_isomorphisms(a, b, 1).size() == 1);
}

TEST_CASE("Graph isomorphism refuses different molecules",
          "[packing][isomorphism]") {
  const auto acid = acetic_acid_graph({0, 1, 2, 3, 4, 5, 6, 7});
  // methyl formate: the same atoms, bonded differently
  const auto ester = occ::core::LabelledGraph::from_edges(
      {6, 6, 8, 8, 1, 1, 1, 1},
      {{0, 2}, {0, 3}, {3, 1}, {1, 4}, {1, 5}, {1, 6}, {0, 7}});
  REQUIRE(occ::core::graph_isomorphisms(acid, ester).empty());
}

TEST_CASE("Heavy atoms alone are used only when they fix the orientation",
          "[packing][heavy]") {
  auto check = [](std::vector<int> z, std::vector<double> xyz) {
    IVec nums = Eigen::Map<Eigen::VectorXi>(z.data(), z.size());
    Mat3N pos = Eigen::Map<Mat3N>(xyz.data(), 3, z.size());
    return desc::heavy_atoms_suffice(nums, pos);
  };
  // ethylene: the carbons lie on a line its hydrogens leave
  REQUIRE_FALSE(
      check({6, 6, 1, 1, 1, 1}, {-0.67, 0, 0, 0.67, 0, 0, -1.23, 0.92, 0, -1.23,
                                 -0.92, 0, 1.23, 0.92, 0, 1.23, -0.92, 0}));
  // CO2 is linear as a whole
  REQUIRE(check({8, 6, 8}, {-1.16, 0, 0, 0, 0, 0, 1.16, 0, 0}));
  // water has one heavy atom
  REQUIRE_FALSE(check({8, 1, 1}, {0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0}));
  // acetic acid's heavy atoms span a plane
  REQUIRE(
      check({6, 6, 8, 8}, {0, 0, 0, 1.5, 0, 0, -0.6, 1.0, 0, -0.6, -1.1, 0}));
}

TEST_CASE("A cluster keeps the whole shell tied with its last place",
          "[packing][cluster]") {
  const auto crystal = simple_cubic();
  const auto cluster = desc::packing_cluster(crystal, 0, 15, 14.0, true);
  // the 6 at a, then all 12 at a sqrt 2 though only 9 are asked for
  REQUIRE(cluster.neighbours.size() == 18);
  REQUIRE(cluster.untied == 6);
  REQUIRE(cluster.scored == 15);
  REQUIRE_THAT(
      (cluster.neighbours[0].centroid - cluster.central.centroid).norm(),
      WithinAbs(4.0, 1e-9));

  const auto exact = desc::packing_cluster(crystal, 0, 6, 14.0, true);
  REQUIRE(exact.neighbours.size() == 6);
  REQUIRE(exact.untied == -1);
}

TEST_CASE("A cluster search widens when the radius holds too few",
          "[packing][cluster]") {
  const auto crystal = simple_cubic(10.0);
  const auto cluster = desc::packing_cluster(crystal, 0, 15, 5.0, true);
  REQUIRE(cluster.neighbours.size() == 18);
}

TEST_CASE("One structure in two cell settings has the same neighbours",
          "[packing][cluster]") {
  const auto a = fixture("target-vi-a"), b = fixture("target-vi-b");
  const auto ca = desc::packing_cluster(a, 0, 23, 14.0, true);
  const auto cb = desc::packing_cluster(b, 0, 23, 14.0, true);
  REQUIRE(ca.neighbours.size() >= 23);
  REQUIRE(cb.neighbours.size() >= 23);
  for (int i = 0; i < 23; i++) {
    const double da = (ca.neighbours[i].centroid - ca.central.centroid).norm();
    const double db = (cb.neighbours[i].centroid - cb.central.centroid).norm();
    REQUIRE_THAT(da, WithinAbs(db, 1e-3));
  }
}

TEST_CASE("Cluster molecules are whole and count heavy atoms only",
          "[packing][cluster]") {
  const auto crystal = fixture("acetic-a");
  const auto cluster = desc::packing_cluster(crystal, 0, 15, 14.0, true);
  REQUIRE(cluster.central.atomic_numbers.size() == 8);
  REQUIRE(cluster.central.counted.size() == 4);
  for (const auto &m : cluster.neighbours) {
    // every C-C bond intact: no molecule is cut by a cell face
    std::vector<int> carbons;
    for (int i = 0; i < m.atomic_numbers.size(); i++)
      if (m.atomic_numbers(i) == 6)
        carbons.push_back(i);
    REQUIRE(carbons.size() == 2);
    const double cc =
        (m.positions.col(carbons[0]) - m.positions.col(carbons[1])).norm();
    REQUIRE(cc < 1.7);
  }
}

// ---------------------------------------------------------------------------
// Rigid method (klasp's compack)
// ---------------------------------------------------------------------------

namespace rigid = occ::descriptors::rigid;
using occ::Mat3;
using occ::Vec3;

namespace {

Mat3 axis_angle(Vec3 axis, double angle) {
  return Eigen::AngleAxisd(angle, axis.normalized()).toRotationMatrix();
}

// RMSD over the body's atoms placed by each molecule, minimised over its own
// operations: the definition the closed form must reproduce
double brute_force_rmsd(const rigid::RigidBody &body, const Vec3 &ca,
                        const Mat3 &ma, const Vec3 &cb, const Mat3 &mb) {
  double best = 1e300;
  for (const auto &q : body.operations) {
    const Mat3N pa = (ma * body.positions).colwise() + ca;
    const Mat3N pb = (mb * q * body.positions).colwise() + cb;
    best = std::min(best, std::sqrt((pa - pb).colwise().squaredNorm().mean()));
  }
  return best;
}

rigid::RigidBody body_of(std::vector<int> z, std::vector<double> xyz,
                         bool heavy_only = true) {
  IVec nums = Eigen::Map<Eigen::VectorXi>(z.data(), z.size());
  Mat3N pos = Eigen::Map<Mat3N>(xyz.data(), 3, z.size());
  return rigid::make_rigid_body(nums, pos, heavy_only);
}

rigid::RigidBody benzene_ring() {
  std::vector<double> p;
  for (int k = 0; k < 6; k++) {
    p.push_back(1.39 * std::cos(k * occ::units::PI / 3));
    p.push_back(1.39 * std::sin(k * occ::units::PI / 3));
    p.push_back(0.0);
  }
  return body_of({6, 6, 6, 6, 6, 6}, p);
}

rigid::RigidBody lopsided_body() {
  return body_of({6, 8, 7, 6},
                 {0, 0, 0, 1.5, 0.1, 0.2, -0.4, 1.3, 0.7, 0.3, -0.2, -1.6});
}

desc::PackingSimilarityOptions klasp_options() {
  desc::PackingSimilarityOptions opts;
  opts.method = desc::PackingMethod::Rigid;
  opts.allow_inversion = true; // klasp compack's default
  return opts;
}

} // namespace

TEST_CASE("Kabsch stays proper on a planar set unless allowed otherwise",
          "[packing][rigid][kabsch]") {
  Mat3N from(3, 4), onto(3, 4);
  from << 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0;
  onto << 0, -1, 0, -1, 0, 0, 1, 1, 0, 0, 0, 0; // mirrored in x
  Mat3 r;
  Vec3 t;
  // a planar set's mirror is reachable by a half turn out of its plane
  REQUIRE(rigid::kabsch_fit(from, onto, rigid::Handedness::Proper, r, t) <
          1e-9);
  REQUIRE(r.determinant() > 0);
  rigid::kabsch_fit(from, onto, rigid::Handedness::Best, r, t);
  REQUIRE(r.determinant() > 0); // rank deficient: both fit, proper wins
  rigid::kabsch_fit(from, onto, rigid::Handedness::Improper, r, t);
  REQUIRE(r.determinant() < 0);
}

TEST_CASE("Kabsch aligns collinear points along their axis",
          "[packing][rigid][kabsch]") {
  Mat3N from(3, 3), onto(3, 3);
  from << -1, 0, 1, 0, 0, 0, 0, 0, 0;
  const Mat3 turn = axis_angle(Vec3(0.3, -0.5, 0.8), 1.2);
  onto = (turn * from).colwise() + Vec3(1, 2, 3);
  Mat3 r;
  Vec3 t;
  REQUIRE(rigid::kabsch_fit(from, onto, rigid::Handedness::Proper, r, t) <
          1e-10);
}

TEST_CASE("Self-symmetry finds the known point groups",
          "[packing][rigid][symmetry]") {
  const auto ring = benzene_ring();
  REQUIRE(ring.operations.size() == 24); // D6h
  for (const auto &q : ring.operations)
    REQUIRE((q * q.transpose()).isApprox(Mat3::Identity(), 1e-9));
  // water with its hydrogens: C2v
  REQUIRE(body_of({8, 1, 1}, {0, 0, 0.117, 0, 0.757, -0.469, 0, -0.757, -0.469},
                  false)
              .operations.size() == 4);
  REQUIRE(lopsided_body().operations.size() == 1);
}

TEST_CASE("Linear bodies get the linear operations exactly",
          "[packing][rigid][symmetry]") {
  // O=C=O is palindromic: invariant under inversion
  const auto co2 = body_of({8, 6, 8}, {-1.16, 0, 0, 0, 0, 0, 1.16, 0, 0});
  REQUIRE(rigid::placement_rmsd2(co2, Vec3::Zero(), Mat3::Identity(),
                                 Vec3::Zero(), -Mat3::Identity()) < 1e-18);
  // H-C#N is not
  const auto hcn =
      body_of({1, 6, 7}, {-1.06, 0, 0, 0, 0, 0, 1.15, 0, 0}, false);
  REQUIRE(std::sqrt(rigid::placement_rmsd2(hcn, Vec3::Zero(), Mat3::Identity(),
                                           Vec3::Zero(), -Mat3::Identity())) >
          0.5);
  // a slightly bent one keeps them: E, the two mirrors, inversion, closed
  const auto bent = body_of({8, 6, 8}, {-1.16, 0, 0, 0, 0.01, 0, 1.16, 0, 0});
  REQUIRE(bent.operations.size() == 8);
}

TEST_CASE("The closed-form RMSD is the atom-by-atom definition",
          "[packing][rigid][rmsd]") {
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> u(-3.0, 3.0), angle(0.0, 6.283);
  for (const auto &body : {benzene_ring(), lopsided_body()})
    for (int trial = 0; trial < 40; trial++) {
      const Mat3 ma = axis_angle(Vec3(u(rng), u(rng), u(rng)), angle(rng));
      Mat3 mb = axis_angle(Vec3(u(rng), u(rng), u(rng)), angle(rng));
      if (trial % 2)
        mb = -mb; // an improper copy
      const Vec3 ca(u(rng), u(rng), u(rng)), cb(u(rng), u(rng), u(rng));
      REQUIRE_THAT(std::sqrt(rigid::placement_rmsd2(body, ca, ma, cb, mb)),
                   WithinAbs(brute_force_rmsd(body, ca, ma, cb, mb), 1e-9));
    }
}

TEST_CASE("A planar body matches its own mirror image",
          "[packing][rigid][rmsd]") {
  const Mat3 a = axis_angle(Vec3(0.2, 0.9, -0.3), 1.1);
  const Mat3 mirrored =
      a * (Mat3::Identity() - 2 * Vec3::UnitZ() * Vec3::UnitZ().transpose());
  REQUIRE(rigid::placement_rmsd2(benzene_ring(), Vec3::Zero(), a, Vec3::Zero(),
                                 mirrored) < 1e-18);
  REQUIRE(rigid::placement_rmsd2(lopsided_body(), Vec3::Zero(), a, Vec3::Zero(),
                                 mirrored) > 0.01);
}

TEST_CASE("A moved, mirrored, relabelled copy fits the body exactly",
          "[packing][rigid][fit]") {
  std::vector<int> z{6, 8, 7, 6, 1, 1};
  std::vector<double> xyz{0,   0,    0,    1.5, 0.1,  0.2, -0.4, 1.3, 0.7,
                          0.3, -0.2, -1.6, 1.0, -1.0, 0.5, -1.0, 0.4, -0.3};
  IVec nums = Eigen::Map<Eigen::VectorXi>(z.data(), z.size());
  Mat3N pos = Eigen::Map<Mat3N>(xyz.data(), 3, z.size());
  const auto body = rigid::make_rigid_body(nums, pos, false);
  const Mat3 r = -axis_angle(Vec3(1, 2, 3), 0.7);
  Mat3N moved = (r * pos).colwise() + Vec3(4, -2, 1);
  const std::vector<int> order{3, 5, 0, 4, 1, 2};
  Mat3N shuffled(3, 6);
  IVec shuffled_z(6);
  for (int k = 0; k < 6; k++) {
    shuffled.col(k) = moved.col(order[k]);
    shuffled_z(k) = nums(order[k]);
  }
  const auto fit = rigid::fit_to_body(body, shuffled_z, shuffled);
  REQUIRE(fit.ok);
  REQUIRE(fit.rmsd < 1e-8);
  REQUIRE_THAT(fit.orientation.determinant(), WithinAbs(-1.0, 1e-9));
}

TEST_CASE("Rigid: a crystal packs like itself", "[packing][rigid]") {
  const auto a = fixture("acetic-a");
  const auto r = desc::compare_packing(a, a, klasp_options());
  REQUIRE(r.same_packing);
  REQUIRE(r.n_matched == 15);
  REQUIRE(r.rmsd < 1e-6);
}

TEST_CASE("Rigid: klasp's numbers on the fixture pairs", "[packing][rigid]") {
  const auto opts = klasp_options();
  auto both = [&](const std::string &name) {
    const auto a = fixture(name + "-a"), b = fixture(name + "-b");
    return std::pair{desc::compare_packing(a, b, opts),
                     desc::compare_packing(b, a, opts)};
  };
  // klasp compack --fit-to-first, each order: n matched, cluster RMSD
  SECTION("acetic acid minima related by an inversion") {
    auto [ab, ba] = both("acetic");
    REQUIRE(ab.n_matched == 15);
    REQUIRE(ba.n_matched == 15);
    REQUIRE(ab.inverted);
    REQUIRE_THAT(ab.rmsd, WithinAbs(0.1289, 1e-4));
  }
  SECTION("one structure in two cell settings") {
    auto [ab, ba] = both("target-vi");
    REQUIRE(ab.n_matched == 15);
    REQUIRE(ba.n_matched == 15);
    REQUIRE(ab.rmsd < 1e-3);
  }
  SECTION("carboxyl oxygens swapped") {
    auto [ab, ba] = both("acetic-carboxyl");
    REQUIRE(ab.n_matched == 1);
    REQUIRE(ba.n_matched == 1);
    REQUIRE_THAT(ab.rmsd, WithinAbs(0.0846, 1e-4));
  }
  SECTION("near the tolerance") {
    auto [ab, ba] = both("acetic-edge");
    REQUIRE(ab.n_matched == 13);
    REQUIRE(ba.n_matched == 12); // the comparison is not symmetric
    REQUIRE_THAT(ab.rmsd, WithinAbs(0.6241, 1e-4));
    REQUIRE_THAT(ba.rmsd, WithinAbs(0.6154, 1e-4));
  }
}

TEST_CASE("Rigid: a centrosymmetric crystal holds both mirror environments",
          "[packing][rigid]") {
  // without inversion the overlay goes through the inversion-related
  // molecule, a second representative environment of A (klasp: 15, 0.1289)
  auto opts = klasp_options();
  opts.allow_inversion = false;
  const auto r =
      desc::compare_packing(fixture("acetic-a"), fixture("acetic-b"), opts);
  REQUIRE(r.n_matched == 15);
  REQUIRE_FALSE(r.inverted);
  REQUIRE_THAT(r.rmsd, WithinAbs(0.1289, 1e-4));
}

// ---------------------------------------------------------------------------
// Overlay method (cebuns)
// ---------------------------------------------------------------------------

namespace {

desc::PackingSimilarityOptions overlay_options(bool inversion = true) {
  desc::PackingSimilarityOptions opts;
  opts.method = desc::PackingMethod::Overlay;
  opts.allow_inversion = inversion;
  return opts;
}

} // namespace

TEST_CASE("Overlay: cebuns's numbers on the fixture pairs",
          "[packing][overlay]") {
  // cebuns overlayPackings, each order: n matched, cluster RMSD
  auto both = [](const std::string &name, bool inversion) {
    const auto a = fixture(name + "-a"), b = fixture(name + "-b");
    const auto opts = overlay_options(inversion);
    return std::pair{desc::compare_packing(a, b, opts),
                     desc::compare_packing(b, a, opts)};
  };
  SECTION("acetic acid minima related by an inversion") {
    auto [ab, ba] = both("acetic", true);
    REQUIRE(ab.n_matched == 15);
    REQUIRE(ba.n_matched == 15);
    REQUIRE(ab.inverted);
    REQUIRE_THAT(ab.rmsd, WithinAbs(0.1291, 1e-4));
  }
  SECTION("one structure in two cell settings") {
    auto [ab, ba] = both("target-vi", true);
    REQUIRE(ab.n_matched == 15);
    REQUIRE(ba.n_matched == 15);
    REQUIRE_FALSE(ab.inverted);
  }
  SECTION("carboxyl oxygens swapped") {
    auto [ab, ba] = both("acetic-carboxyl", true);
    REQUIRE(ab.n_matched == 3);
    REQUIRE(ba.n_matched == 3);
    REQUIRE_THAT(ab.rmsd, WithinAbs(0.6289, 1e-4));
  }
  SECTION("near the tolerance") {
    auto [ab, ba] = both("acetic-edge", true);
    REQUIRE(ab.n_matched == 13);
    REQUIRE(ba.n_matched == 12);
    REQUIRE_THAT(ab.rmsd, WithinAbs(0.6241, 1e-4));
    for (const auto &m : ab.matches)
      REQUIRE((m.rmsd <= 1.0) == m.matched);
  }
}

// ---------------------------------------------------------------------------
// Every method
// ---------------------------------------------------------------------------

namespace {

// the same crystal with its asymmetric unit listed in another order
Crystal shuffled(const Crystal &c) {
  const auto &asym = c.asymmetric_unit();
  const int n = static_cast<int>(asym.atomic_numbers.size());
  Mat3N pos(3, n);
  IVec nums(n);
  for (int k = 0; k < n; k++) {
    const int from = (3 * k + 1) % n; // n = 8: a permutation
    pos.col(k) = asym.positions.col(from);
    nums(k) = asym.atomic_numbers(from);
  }
  return Crystal(occ::crystal::AsymmetricUnit(pos, nums), c.space_group(),
                 c.unit_cell());
}

// the same fractional coordinates in a cell scaled by `factor`
Crystal scaled(const Crystal &c, double factor) {
  const auto &uc = c.unit_cell();
  return Crystal(c.asymmetric_unit(), c.space_group(),
                 occ::crystal::UnitCell(uc.lengths() * factor, uc.angles()));
}

} // namespace

TEST_CASE("Every method: invariant to atom order, tolerant of small strain, "
          "and tells packings apart",
          "[packing][methods]") {
  const auto a = fixture("acetic-a");
  for (auto method :
       {desc::PackingMethod::Rigid, desc::PackingMethod::Overlay}) {
    desc::PackingSimilarityOptions opts;
    opts.method = method;
    opts.allow_inversion = true;
    INFO("method " << static_cast<int>(method));
    const auto same = desc::compare_packing(a, shuffled(a), opts);
    REQUIRE(same.same_packing);
    REQUIRE(same.rmsd < 1e-6);
    // the molecules it was scored on, a tied shell trimmed to its places
    REQUIRE(static_cast<int>(same.matches.size()) == same.n_neighbours);
    const auto strained = desc::compare_packing(a, scaled(a, 1.04), opts);
    REQUIRE(strained.same_packing);
    REQUIRE(strained.rmsd > 0.05); // and the RMSD says so
    // two different packings of the compound
    REQUIRE_FALSE(desc::compare_packing(a, fixture("acetic-carboxyl-a"), opts)
                      .same_packing);
  }
}

// ---------------------------------------------------------------------------
// Compack method (as published)
// ---------------------------------------------------------------------------

namespace {

desc::PackingSimilarityOptions compack_options(bool inversion = true) {
  desc::PackingSimilarityOptions opts;
  opts.method = desc::PackingMethod::Compack;
  opts.allow_inversion = inversion;
  return opts;
}

} // namespace

TEST_CASE("Compack: the fixture pairs", "[packing][compack]") {
  SECTION("inversion-related minima: the overlay says which way they match") {
    const auto a = fixture("acetic-a"), b = fixture("acetic-b");
    const auto inverted = desc::compare_packing(a, b, compack_options(true));
    REQUIRE(inverted.same_packing);
    REQUIRE(inverted.inverted);
    // the same RMSD as the atom overlay finds
    REQUIRE_THAT(inverted.rmsd, WithinAbs(0.1291, 1e-4));
    // distances cannot see the mirror: the match found is still the mirror
    // image, which in a crystal with an inversion centre is a proper match
    // around the inversion-related molecule
    const auto proper = desc::compare_packing(a, b, compack_options(false));
    REQUIRE(proper.same_packing);
    REQUIRE(proper.inverted);
  }
  SECTION("one structure in two cell settings") {
    const auto r = desc::compare_packing(
        fixture("target-vi-a"), fixture("target-vi-b"), compack_options());
    REQUIRE(r.n_matched == 15);
    REQUIRE(r.rmsd < 1e-3);
  }
  SECTION("carboxyl oxygens swapped: atom types keep them apart") {
    const auto r =
        desc::compare_packing(fixture("acetic-carboxyl-a"),
                              fixture("acetic-carboxyl-b"), compack_options());
    REQUIRE_FALSE(r.same_packing);
    REQUIRE(r.n_matched == 3); // as the overlay method finds
  }
  SECTION("partial matches are one consistent arrangement") {
    // distances between every pair of query molecules, not only those in
    // contact: otherwise neighbours that never touch can each match while
    // no single overlay fits them all
    for (const std::string name : {"acetic-carboxyl", "acetic-edge"}) {
      const auto r = desc::compare_packing(
          fixture(name + "-a"), fixture(name + "-b"), compack_options());
      for (const auto &m : r.matches)
        if (m.matched)
          REQUIRE(m.rmsd < 1.0);
    }
    // klasp's and cebuns's count
    REQUIRE(desc::compare_packing(fixture("acetic-edge-a"),
                                  fixture("acetic-edge-b"), compack_options())
                .n_matched == 13);
  }
}

TEST_CASE("Every method: matched images overlay onto each other",
          "[packing][methods]") {
  const auto a = fixture("acetic-a"), b = fixture("acetic-b");
  auto centroid = [](const Crystal &c, const desc::MoleculeImage &image) {
    const auto &m = c.unit_cell_molecules()[image.molecule];
    return occ::Vec3(m.positions().rowwise().mean() +
                     c.unit_cell().direct() * image.shift.cast<double>());
  };
  for (auto method : {desc::PackingMethod::Compack, desc::PackingMethod::Rigid,
                      desc::PackingMethod::Overlay}) {
    INFO("method " << static_cast<int>(method));
    desc::PackingSimilarityOptions opts;
    opts.method = method;
    opts.allow_inversion = true;
    const auto r = desc::compare_packing(a, b, opts);
    REQUIRE(r.same_packing);
    auto moved = [&](const desc::MoleculeImage &image) {
      return occ::Vec3(r.rotation * centroid(a, image) + r.translation);
    };
    REQUIRE(
        (moved(r.reference_central) - centroid(b, r.candidate_central)).norm() <
        0.5);
    for (const auto &m : r.matches) {
      REQUIRE(m.matched);
      REQUIRE(
          (moved(m.reference_image) - centroid(b, m.candidate_image)).norm() <
          1.0);
    }
  }
}
