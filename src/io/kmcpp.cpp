#include <nlohmann/json.hpp>
#include <occ/core/log.h>
#include <occ/crystal/crystal.h>
#include <occ/io/core_json.h>
#include <occ/io/eigen_json.h>
#include <occ/io/kmcpp.h>

namespace occ::io::kmcpp {

InputWriter::InputWriter(const std::string &filename)
    : m_owned_destination(filename), m_dest(m_owned_destination) {}

InputWriter::InputWriter(std::ostream &stream) : m_dest(stream) {}

void InputWriter::write(const occ::crystal::Crystal &crystal,
                        const occ::crystal::CrystalDimers &uc_dimers,
                        const std::vector<double> &solution_term) {

  nlohmann::json j;
  j["title"] = "title";
  const auto &uc_molecules = crystal.unit_cell_molecules();
  j["unique_sites"] = uc_molecules.size();
  const auto &neighbors = uc_dimers.molecule_neighbors;
  nlohmann::json repr;
  repr["kind"] = "atoms";
  // one lattice vector per row (the direct matrix holds them as columns)
  j["lattice_vectors"] = crystal.unit_cell().direct().transpose().eval();
  j["lattice_convention"] = "vectors";
  repr["elements"] = {};
  repr["positions"] = {};
  j["solution term"] = solution_term;
  j["neighbor_offsets"] = {};
  size_t uc_idx_a = 0;
  j["neighbor_energies"] = {};
  for (const auto &mol : uc_molecules) {
    nlohmann::json molj = mol;
    repr["elements"].push_back(molj["elements"]);
    repr["positions"].push_back(molj["positions"]);
    j["neighbor_energies"].push_back(nlohmann::json::array({}));
    std::vector<std::vector<int>> shifts;
    for (const auto &[n, unique_index] : neighbors[uc_idx_a]) {
      // lattice offset of b relative to a: the neighbor's cell shift includes
      // the unit cell molecules' own (gamma point) shifts, remove them so
      // that neighbor lists are mutually inverse
      const auto uc_idx_b = n.b().unit_cell_molecule_idx();
      const IVec3 uc_shift = n.b().cell_shift() -
                             uc_molecules[uc_idx_b].cell_shift() -
                             (n.a().cell_shift() - mol.cell_shift());
      shifts.push_back({uc_shift[0], uc_shift[1], uc_shift[2], uc_idx_b});
    }
    j["neighbor_offsets"][uc_idx_a] = shifts;
    const auto &neighbors_a = neighbors[uc_idx_a];
    occ::log::debug("Generating all combinations for {} neighbors",
                    neighbors_a.size());
    nlohmann::json components = nlohmann::json::array();
    nlohmann::json vectors = nlohmann::json::array();
    for (const auto &[n, unique_index] : neighbors_a) {
      const occ::Vec3 v = n.v_ab();
      vectors.push_back({v(0), v(1), v(2)});
      j["neighbor_energies"][uc_idx_a].push_back(n.interaction_energy());
      nlohmann::json c = nlohmann::json::object();
      for (const auto &[key, value] : n.interaction_energies())
        c[key] = value;
      components.push_back(c);
    }
    j["neighbor_energy_components"].push_back(components);
    // centroid of A to centroid of B (Angstrom), unambiguous whatever the
    // molecule's own cell
    j["neighbor_vectors"].push_back(vectors);
    const occ::Vec3 centroid = mol.centroid();
    j["molecule_centroids"].push_back({centroid(0), centroid(1), centroid(2)});
    uc_idx_a++;
  }
  j["representation"] = repr;

  m_dest << j.dump(2);
}

} // namespace occ::io::kmcpp
