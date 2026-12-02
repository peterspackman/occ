#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <occ/io/cifparser.h>
#include <occ/tui/scene.h>
#include <occ/tui/viewer.h>

using Catch::Matchers::WithinAbs;
namespace tui = occ::tui;
using Kind = tui::Direction::Kind;

namespace {
occ::crystal::Crystal acetic() {
  occ::io::CifParser parser;
  return *parser.parse_crystal_from_file(std::string(OCC_TEST_DATA_DIR) +
                                         "/compack/acetic-a.cif");
}
} // namespace

TEST_CASE("Directions parse in crystallographic notation", "[tui]") {
  auto check = [](const std::string &text, occ::IVec3 indices, Kind kind) {
    const auto d = tui::parse_direction(text);
    REQUIRE(d.indices == indices);
    REQUIRE(d.kind == kind);
  };
  check("[111]", {1, 1, 1}, Kind::Uvw);
  check("(001)", {0, 0, 1}, Kind::Hkl);
  check("1-10", {1, -1, 0}, Kind::Uvw);
  check("10 -2 1", {10, -2, 1}, Kind::Uvw);
  check("c*", {0, 0, 1}, Kind::Hkl);
  check("y", {0, 1, 0}, Kind::Cartesian);
  REQUIRE_THROWS(tui::parse_direction("[000]"));
  REQUIRE_THROWS(tui::parse_direction("[11]"));
  REQUIRE_THROWS(tui::parse_direction("abc"));
  REQUIRE(tui::format_direction(tui::parse_direction("10 -2 1")) ==
          "[10 -2 1]");
  REQUIRE(tui::format_direction(tui::parse_direction("(1-10)")) == "(1-10)");
}

TEST_CASE("Views look along the direction asked for", "[tui]") {
  const auto crystal = acetic();
  const occ::Mat3 r = tui::view_rotation({{0, 0, 1}, Kind::Uvw}, &crystal);
  REQUIRE((r * r.transpose()).isApprox(occ::Mat3::Identity(), 1e-12));
  REQUIRE_THAT(r.determinant(), WithinAbs(1.0, 1e-12));
  // c points out of the screen
  const occ::Vec3 c = crystal.unit_cell().direct().col(2).normalized();
  REQUIRE_THAT((r * c).z(), WithinAbs(1.0, 1e-12));
  // (hkl) looks along the plane normal, perpendicular to a and b
  const occ::Mat3 n = tui::view_rotation({{0, 0, 1}, Kind::Hkl}, &crystal);
  REQUIRE_THAT((n * crystal.unit_cell().direct().col(0)).z(),
               WithinAbs(0.0, 1e-10));
}

TEST_CASE("A sphere covers its disc and is lit from the upper left", "[tui]") {
  tui::Pixels px(41, 41);
  tui::ZBuffer z(41, 41);
  occ::Mat3N c = occ::Mat3N::Zero(3, 1);
  occ::Vec r(1);
  r << 1.0;
  tui::Projection proj{20.0, -20.5 / 20.0, 20.5 / 20.0};
  tui::draw_spheres(px, z, c, r, {tui::Color(200, 200, 200)}, proj, {});
  int covered = 0;
  for (int i = 0; i < 41; i++)
    for (int j = 0; j < 41; j++)
      covered += px.covered(i, j);
  // pi r^2 pixels, give or take the edge
  REQUIRE(std::abs(covered - 3.14159 * 400) < 60);
  REQUIRE(px.rgb(12, 12).sum() > px.rgb(28, 28).sum());
}

TEST_CASE("A crystal renders as text without a terminal", "[tui]") {
  tui::RenderOptions o;
  o.cols = 40;
  o.terminal = tui::Terminal{tui::ColorDepth::None, false};
  const auto text = tui::render(acetic(), o);
  REQUIRE(text.find('@') != std::string::npos);
  REQUIRE(text.find('\x1b') == std::string::npos);
  o.terminal = tui::Terminal{tui::ColorDepth::TrueColor, false};
  REQUIRE(tui::render(acetic(), o).find("\x1b[38;2;") != std::string::npos);
}

TEST_CASE("The bonding of a molecular crystal does not percolate", "[tui]") {
  REQUIRE_FALSE(tui::bonding_percolates(acetic()));
}

TEST_CASE("Colours map to the nearest of the 256", "[tui]") {
  REQUIRE(tui::to_256(tui::Color(255, 0, 0)) == 196);
  REQUIRE(tui::to_256(tui::Color(128, 128, 128)) == 244);
}
