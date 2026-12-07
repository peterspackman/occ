#pragma once
/// A minimal extended-XYZ reader for DES-XFF structures (klasp's conventions):
/// per-atom species and positions (Angstrom), an
/// optional integer `molecule` column grouping atoms into molecules, an
/// optional `Lattice` (Angstrom, the a, b, c vectors in turn), and the
/// comment line's other key=value pairs kept as text.
#include <map>
#include <occ/desxff/evaluator.h>
#include <optional>
#include <string>
#include <vector>

namespace occ::desxff {

/// Angstrom to Bohr for extended-XYZ structures, read and written: klasp's
/// (CODATA 2018). occ's own (CODATA 2014) differs by 4e-10 relative, which
/// matters only when comparing energies with klasp's to that precision --
/// and they are.
inline constexpr double kExtxyzAngstromToBohr = 1.0 / 0.529177210903;

struct ExtxyzFrame {
  std::vector<std::string> species;
  Mat3N positions;             ///< Angstrom
  std::vector<int> molecule;   ///< empty: the frame is one molecule
  std::optional<Mat3> lattice; ///< columns a, b, c (Angstrom)
  std::map<std::string, std::string> info;
};

std::vector<ExtxyzFrame> read_extxyz(const std::string &path);
std::vector<ExtxyzFrame> parse_extxyz(const std::string &contents);

/// The frame's cell vectors as columns in Bohr, if it has a Lattice.
std::optional<Mat3> cell(const ExtxyzFrame &frame);

/// The molecules of a frame as a DES-XFF structure: grouped by the molecule
/// column (in order of first appearance), each matched to the first template
/// with its element list, positions in Bohr.
std::vector<PlacedMolecule> placed_molecules(const Model &model,
                                             const ExtxyzFrame &frame);

} // namespace occ::desxff
