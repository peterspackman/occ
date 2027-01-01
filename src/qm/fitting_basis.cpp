#include <algorithm>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <occ/core/data_directory.h>
#include <occ/core/log.h>
#include <occ/qm/fitting_basis.h>
#include <unordered_map>

namespace fs = std::filesystem;

namespace occ::qm {

namespace {

struct FittingDefaults {
  std::string jk_default{"def2-universal-jkfit"};
  std::string j_default{"def2-universal-jfit"};
  std::string corr_default{"def2-tzvp-rifit"};
  int cosx_nbf_crossover{600};
  int cosx_nocc_crossover_emint{75};
  // orbital basis name -> {jk, corr}; either may be empty (use default).
  std::unordered_map<std::string, std::pair<std::string, std::string>> map;
};

std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

// Normalise an orbital basis name to the form used as a key in the JSON map:
// lowercase, without a trailing ".json".
std::string canonical_key(const std::string &name) {
  std::string key = to_lower(name);
  if (key.ends_with(".json"))
    key.erase(key.size() - 5);
  return key;
}

FittingDefaults load_defaults() {
  FittingDefaults defaults;

  const char *dir = occ::get_data_directory();
  std::string base = dir ? std::string(dir) : std::string(".");
  fs::path path = fs::path(base) / "basis" / "fitting_defaults.json";

  if (!fs::exists(path)) {
    occ::log::debug("fitting_defaults.json not found at {}; using built-in "
                    "auxiliary basis defaults",
                    path.string());
    return defaults;
  }

  try {
    std::ifstream file(path.string());
    nlohmann::json j;
    file >> j;

    if (j.contains("scf_jk_default"))
      defaults.jk_default = j.at("scf_jk_default").get<std::string>();
    if (j.contains("scf_j_default"))
      defaults.j_default = j.at("scf_j_default").get<std::string>();
    if (j.contains("corr_default"))
      defaults.corr_default = j.at("corr_default").get<std::string>();
    if (j.contains("policy")) {
      const auto &policy = j.at("policy");
      defaults.cosx_nbf_crossover =
          policy.value("cosx_nbf_crossover", defaults.cosx_nbf_crossover);
      defaults.cosx_nocc_crossover_emint = policy.value(
          "cosx_nocc_crossover_emint", defaults.cosx_nocc_crossover_emint);
    }

    if (j.contains("map")) {
      for (const auto &[name, entry] : j.at("map").items()) {
        std::string jk = entry.value("jk", std::string{});
        std::string corr = entry.value("corr", std::string{});
        defaults.map[canonical_key(name)] = {jk, corr};
      }
    }
    occ::log::debug("Loaded {} auxiliary basis defaults from {}",
                    defaults.map.size(), path.string());
  } catch (const std::exception &e) {
    occ::log::warn("Failed to parse {}: {}; using built-in auxiliary basis "
                   "defaults",
                   path.string(), e.what());
    return FittingDefaults{};
  }

  return defaults;
}

const FittingDefaults &defaults() {
  static const FittingDefaults instance = load_defaults();
  return instance;
}

} // namespace

std::string resolve_fitting_basis(const std::string &orbital_basis_name,
                                  FittingKind kind) {
  const FittingDefaults &d = defaults();
  // Coulomb-only fitting: a basis-specific JK fit if there is one (it serves
  // J as well), else the universal J fit (def2/J).
  if (kind == FittingKind::J) {
    auto it = d.map.find(canonical_key(orbital_basis_name));
    if (it != d.map.end() && !it->second.first.empty())
      return it->second.first;
    return d.j_default;
  }
  const std::string &fallback =
      (kind == FittingKind::JK) ? d.jk_default : d.corr_default;

  auto it = d.map.find(canonical_key(orbital_basis_name));
  if (it != d.map.end()) {
    const std::string &mapped =
        (kind == FittingKind::JK) ? it->second.first : it->second.second;
    if (!mapped.empty())
      return mapped;
  }
  return fallback;
}

int cosx_nbf_crossover() { return defaults().cosx_nbf_crossover; }

int cosx_nocc_crossover_emint() {
  return defaults().cosx_nocc_crossover_emint;
}

} // namespace occ::qm
