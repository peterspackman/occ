#include <cctype>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <fmt/format.h>
#include <occ/core/log.h>
#include <occ/core/molecule.h>
#include <occ/core/units.h>
#include <occ/core/element.h>
#include <occ/io/occ_input.h>
#include <occ/io/xyz.h>
#include <scn/scan.h>

namespace fs = std::filesystem;

namespace occ::io {
using occ::core::Element;
using Position = std::array<double, 3>;

XyzFileReader::XyzFileReader(const std::string &filename) {
  std::ifstream file(filename);
  if (!file.good()) {
    throw std::runtime_error(
        fmt::format("Could not open file: '{}'", filename));
  }
  parse(file);
}

XyzFileReader::XyzFileReader(std::istream &stream) { parse(stream); }

namespace {
// An element from an xyz token: a symbol in any case (o, Cl, CL) or an
// atomic number.
Element xyz_element(const std::string &token, const std::string &line) {
  if (!token.empty() &&
      std::all_of(token.begin(), token.end(),
                  [](unsigned char c) { return std::isdigit(c); })) {
    const int z = std::stoi(token);
    if (z < 1 || z > 118)
      throw std::runtime_error(
          fmt::format("xyz: no element with atomic number {}: '{}'", z, line));
    return Element(z);
  }
  std::string symbol = token;
  for (size_t k = 0; k < symbol.size(); k++)
    symbol[k] = k == 0 ? std::toupper(static_cast<unsigned char>(symbol[k]))
                       : std::tolower(static_cast<unsigned char>(symbol[k]));
  Element element(symbol, /* exact_match = */ true);
  if (element.atomic_number() == 0)
    throw std::runtime_error(
        fmt::format("xyz: unknown element '{}' in line '{}'", token, line));
  return element;
}
} // namespace

void XyzFileReader::parse(std::istream &is) {
  std::string line;
  std::getline(is, line);
  auto result = scn::scan<int>(line, "{}");
  if (!result)
    throw std::runtime_error(
        fmt::format("xyz: the first line should be the atom count: '{}'",
                    line));
  const int expected = result->value();
  int num_atoms = expected;
  positions.reserve(num_atoms);
  elements.reserve(num_atoms);
  // comment line
  std::getline(is, comment);
  while (num_atoms > 0 && std::getline(is, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos)
      continue;
    auto result =
        scn::scan<std::string, double, double, double>(line, "{} {} {} {}");
    if (!result)
      throw std::runtime_error(
          fmt::format("xyz: expected 'element x y z': '{}'", line));
    auto &[el, x, y, z] = result->values();
    elements.emplace_back(xyz_element(el, line));
    positions.emplace_back(std::array<double, 3>{x, y, z});
    num_atoms--;
  }
  if (num_atoms > 0)
    throw std::runtime_error(fmt::format(
        "xyz: the file says {} atoms but has {}", expected,
        expected - num_atoms));
  // anything after the first frame: another frame, which is not read
  while (std::getline(is, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos)
      continue;
    occ::log::warn("xyz: the file holds more than one frame; only the first "
                   "is used");
    break;
  }
}

void XyzFileReader::update_occ_input(OccInput &result) const {
  result.geometry.positions = positions;
  result.geometry.elements = elements;
}

bool XyzFileReader::is_likely_xyz_filename(const std::string &filename) {
  fs::path path(filename);
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return ext == ".xyz";
}

OccInput XyzFileReader::as_occ_input() const {
  OccInput result;
  update_occ_input(result);
  return result;
}

occ::core::Molecule molecule_from_xyz_file(const std::string &filename) {
  XyzFileReader xyz(filename);
  return occ::core::Molecule(xyz.elements, xyz.positions);
}

occ::core::Molecule molecule_from_xyz_string(const std::string &contents) {
  std::istringstream is(contents);
  if (not is.good()) {
    throw std::runtime_error(
        fmt::format("Could read xyz from string: '{}'", contents));
  }
  XyzFileReader xyz(is);
  return occ::core::Molecule(xyz.elements, xyz.positions);
}

std::string to_xyz_string(const occ::core::Molecule &molecule) {
  return to_xyz_string(molecule, "");
}

std::string to_xyz_string(const occ::core::Molecule &molecule, const std::string &comment) {
  const auto &atoms = molecule.atoms();
  const auto &positions = molecule.positions();
  
  std::ostringstream oss;
  oss << atoms.size() << "\n";
  oss << comment << "\n";
  
  for (size_t i = 0; i < atoms.size(); i++) {
    const auto &atom = atoms[i];
    oss << fmt::format("{:2s} {:12.8f} {:12.8f} {:12.8f}\n",
                       occ::core::Element(atom.atomic_number).symbol(),
                       positions(0, i), positions(1, i), positions(2, i));
  }
  
  return oss.str();
}

} // namespace occ::io
