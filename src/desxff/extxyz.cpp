#include <fmt/core.h>
#include <fstream>
#include <occ/desxff/extxyz.h>
#include <sstream>
#include <stdexcept>

namespace occ::desxff {

namespace {

/// key=value pairs of an extended-XYZ comment line; values may be quoted.
std::map<std::string, std::string> parse_info(const std::string &line) {
  std::map<std::string, std::string> out;
  size_t i = 0;
  const size_t n = line.size();
  auto skip_space = [&]() {
    while (i < n && std::isspace(static_cast<unsigned char>(line[i])))
      ++i;
  };
  while (true) {
    skip_space();
    if (i >= n)
      break;
    const size_t k0 = i;
    while (i < n && line[i] != '=' &&
           !std::isspace(static_cast<unsigned char>(line[i])))
      ++i;
    const std::string key = line.substr(k0, i - k0);
    if (i >= n || line[i] != '=') {
      out[key] = "T"; // a bare flag
      continue;
    }
    ++i;
    std::string value;
    if (i < n && (line[i] == '"' || line[i] == '\'')) {
      const char q = line[i++];
      const size_t v0 = i;
      while (i < n && line[i] != q)
        ++i;
      value = line.substr(v0, i - v0);
      if (i < n)
        ++i;
    } else {
      const size_t v0 = i;
      while (i < n && !std::isspace(static_cast<unsigned char>(line[i])))
        ++i;
      value = line.substr(v0, i - v0);
    }
    out[key] = value;
  }
  return out;
}

struct Column {
  std::string name;
  char type;
  int count;
};

std::vector<Column> parse_properties(const std::string &spec) {
  std::vector<Column> cols;
  std::vector<std::string> parts;
  std::stringstream ss(spec);
  std::string item;
  while (std::getline(ss, item, ':'))
    parts.push_back(item);
  if (parts.size() % 3 != 0)
    throw std::runtime_error("extxyz: malformed Properties=" + spec);
  for (size_t k = 0; k < parts.size(); k += 3)
    cols.push_back({parts[k], parts[k + 1].empty() ? 'S' : parts[k + 1][0],
                    std::stoi(parts[k + 2])});
  return cols;
}

} // namespace

std::vector<ExtxyzFrame> parse_extxyz(const std::string &contents) {
  std::vector<ExtxyzFrame> frames;
  std::istringstream in(contents);
  std::string line;
  while (std::getline(in, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos)
      continue;
    const int n = std::stoi(line);
    std::string comment;
    if (!std::getline(in, comment))
      throw std::runtime_error("extxyz: missing comment line");
    ExtxyzFrame f;
    f.info = parse_info(comment);
    const auto cols =
        parse_properties(f.info.count("Properties") ? f.info.at("Properties")
                                                    : "species:S:1:pos:R:3");
    f.info.erase("Properties");
    if (f.info.count("Lattice")) {
      std::istringstream ls(f.info.at("Lattice"));
      Mat3 L;
      for (int c = 0; c < 3; ++c)
        for (int k = 0; k < 3; ++k)
          ls >> L(k, c);
      if (!ls)
        throw std::runtime_error("extxyz: Lattice needs 9 numbers");
      f.lattice = L;
      f.info.erase("Lattice");
    }
    f.species.resize(n);
    f.positions.resize(3, n);
    bool has_molecule = false;
    for (const auto &c : cols)
      has_molecule |= c.name == "molecule";
    if (has_molecule)
      f.molecule.resize(n);
    for (int a = 0; a < n; ++a) {
      if (!std::getline(in, line))
        throw std::runtime_error(fmt::format(
            "extxyz: frame {} ends after {} of {} atoms", frames.size(), a, n));
      std::istringstream ls(line);
      for (const auto &c : cols) {
        for (int k = 0; k < c.count; ++k) {
          std::string tok;
          if (!(ls >> tok))
            throw std::runtime_error(
                fmt::format("extxyz: frame {} atom {} is missing column '{}'",
                            frames.size(), a, c.name));
          if (c.name == "species")
            f.species[a] = tok;
          else if (c.name == "pos")
            f.positions(k, a) = std::stod(tok);
          else if (c.name == "molecule")
            f.molecule[a] = std::stoi(tok);
        }
      }
    }
    frames.push_back(std::move(f));
  }
  return frames;
}

std::vector<ExtxyzFrame> read_extxyz(const std::string &path) {
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return parse_extxyz(ss.str());
}

std::vector<PlacedMolecule> placed_molecules(const Model &model,
                                             const ExtxyzFrame &frame) {
  const int n = static_cast<int>(frame.species.size());
  // atoms of each molecule label, labels in order of first appearance
  std::vector<int> labels;
  std::vector<std::vector<int>> members;
  for (int a = 0; a < n; ++a) {
    const int lab = frame.molecule.empty() ? 0 : frame.molecule[a];
    auto it = std::find(labels.begin(), labels.end(), lab);
    if (it == labels.end()) {
      labels.push_back(lab);
      members.push_back({a});
    } else {
      members[it - labels.begin()].push_back(a);
    }
  }
  std::vector<PlacedMolecule> out;
  for (size_t m = 0; m < members.size(); ++m) {
    std::vector<std::string> el;
    for (int a : members[m])
      el.push_back(frame.species[a]);
    const int t = model.find_template(el);
    if (t < 0)
      throw std::runtime_error(fmt::format(
          "molecule {} ({} atoms) matches no template of the model, by "
          "elements in order",
          labels[m], el.size()));
    PlacedMolecule pm;
    pm.template_index = t;
    pm.positions.resize(3, members[m].size());
    for (size_t k = 0; k < members[m].size(); ++k)
      pm.positions.col(k) =
          frame.positions.col(members[m][k]) * kExtxyzAngstromToBohr;
    out.push_back(std::move(pm));
  }
  return out;
}

std::optional<Mat3> cell(const ExtxyzFrame &frame) {
  if (!frame.lattice)
    return std::nullopt;
  return Mat3(*frame.lattice * kExtxyzAngstromToBohr);
}

} // namespace occ::desxff
