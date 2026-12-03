#include <filesystem>
#include <fmt/core.h>
#include <fmt/ranges.h>
#include <fstream>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include <occ/core/log.h>
#include <occ/core/parallel.h>
#include <occ/core/progress.h>
#include <occ/descriptors/packing_similarity.h>
#include <occ/io/cifparser.h>
#include <occ/io/load_geometry.h>
#include <occ/main/occ_compack.h>
#include <occ/tui/viewer.h>
#include <optional>
#include <stdexcept>

namespace occ::main {

namespace desc = occ::descriptors;
using occ::crystal::Crystal;

namespace {

desc::PackingMethod method_from(const std::string &name) {
  if (name == "compack")
    return desc::PackingMethod::Compack;
  if (name == "rigid")
    return desc::PackingMethod::Rigid;
  if (name == "overlay")
    return desc::PackingMethod::Overlay;
  throw std::runtime_error("unknown packing similarity method: " + name);
}

struct Outcome {
  desc::PackingSimilarity result;
  std::string error;
};

// A structure as the comparison keeps it: its name and prepared clusters,
// the crystal itself dropped.
struct Entry {
  std::string name;
  desc::PreparedPacking prepared;
  std::string error;
  /// Kept only to show it in the viewer
  std::shared_ptr<const Crystal> crystal;
};

// Read the structures a batch at a time, preparing each batch in parallel:
// `visit` sees them in file order, and only a batch of crystals is ever in
// memory.
void for_each_structure(
    const std::vector<std::string> &files,
    const std::function<desc::PackingComparer &(const Crystal &)> &comparer,
    const std::function<void(Entry &&)> &visit, bool keep_crystals = false) {
  constexpr size_t batch_size = 64;
  std::vector<std::pair<std::string, Crystal>> batch;
  // the total grows as each file is opened and its blocks counted
  occ::core::ProgressTracker progress(0, "preparing structures");
  size_t done = 0, total = 0;
  auto flush = [&]() {
    if (batch.empty())
      return;
    auto &c = comparer(batch.front().second);
    std::vector<Entry> entries(batch.size());
    occ::parallel::parallel_for(size_t(0), batch.size(), [&](size_t k) {
      entries[k].name = batch[k].first;
      try {
        entries[k].prepared = c.prepare(batch[k].second);
      } catch (const std::exception &e) {
        entries[k].error = e.what();
      }
    });
    if (keep_crystals)
      for (size_t k = 0; k < batch.size(); k++)
        entries[k].crystal =
            std::make_shared<const Crystal>(std::move(batch[k].second));
    done += batch.size();
    batch.clear();
    for (auto &e : entries)
      visit(std::move(e));
    progress.update(done, total);
  };
  for (const auto &filename : files) {
    const auto stem = std::filesystem::path(filename).stem().string();
    occ::io::for_each_crystal_block(
        filename, [&](occ::io::CrystalBlock &&block) {
          if (block.index == 0)
            total += block.count;
          const std::string name =
              occ::io::CifParser::is_likely_cif_filename(filename)
                  ? fmt::format("{}:{}", stem, block.name)
                  : stem;
          if (!block.crystal) {
            occ::log::warn("skipping {}: {}", name, block.error);
            progress.update(++done, total);
            return;
          }
          batch.emplace_back(name, std::move(*block.crystal));
          if (batch.size() >= batch_size)
            flush();
        });
  }
  flush();
  progress.clear();
}

std::string summary(const Outcome &o) {
  if (!o.error.empty())
    return "error: " + o.error;
  const auto &r = o.result;
  if (!r.valid)
    return "nothing to compare";
  return fmt::format("{:2d}/{:<2d}  rmsd {:7.4f}{}{}", r.n_matched,
                     r.n_neighbours, r.rmsd, r.inverted ? "  inverted" : "",
                     r.same_packing ? "  same packing" : "");
}

nlohmann::json to_json(const Outcome &o) {
  nlohmann::json j;
  if (!o.error.empty()) {
    j["error"] = o.error;
    return j;
  }
  const auto &r = o.result;
  j["n_matched"] = r.n_matched;
  j["n_neighbours"] = r.n_neighbours;
  j["rmsd"] = r.rmsd;
  j["same_packing"] = r.same_packing;
  j["inverted"] = r.inverted;
  return j;
}

// A molecule image's atoms, Cartesian, in its own crystal's frame.
std::pair<occ::IVec, occ::Mat3N> image_atoms(const Crystal &c,
                                             const desc::MoleculeImage &image) {
  const auto &m = c.unit_cell_molecules().at(image.molecule);
  occ::Mat3N p = m.positions();
  p.colwise() += c.unit_cell().direct() * image.shift.cast<double>();
  return {m.atomic_numbers(), p};
}

const occ::tui::Color reference_colour(150, 200, 255),
    matched_colour(110, 210, 130), loose_colour(235, 190, 80),
    unmatched_colour(240, 100, 100), candidate_colour(150, 150, 160);
// a match further than this (Angstrom) from its partner under the overlay
// is shown as loose: within a criterion's tolerance, but visibly off
constexpr double loose_rmsd = 1.0;

// A's cluster laid over B's by the comparison's overlay: A in ball and
// stick coloured by what became of each molecule (its central one blue, the
// neighbours that found a counterpart green, the ones that did not red,
// tinted by element so atoms stay recognisable), B as a thin grey frame. A
// good match reads as solid colour; where the packings part, grey shows.
occ::tui::Scene overlay_scene(const Crystal &a, const Crystal &b,
                              const desc::PackingSimilarity &r,
                              occ::tui::Style style) {
  using occ::tui::Scene;
  using occ::tui::Style;
  Scene scene;
  scene.centers.resize(3, 0);
  // B: thin grey, in lines when A is, so the two are told apart by weight
  auto add_b = [&](const desc::MoleculeImage &image) {
    if (image.molecule < 0)
      return;
    const auto [z, p] = image_atoms(b, image);
    const bool lines = style == Style::Wireframe;
    Scene s = occ::tui::atoms_scene(
        z, p, lines ? Style::Wireframe : Style::BallAndStick);
    s.radii *= lines ? 1.0 : 0.35;
    for (auto &c : s.colors)
      c = candidate_colour;
    for (auto &bond : s.bonds) {
      bond.color_a = bond.color_b = candidate_colour * 0.8;
      if (lines)
        bond.width = 0.5;
      else
        bond.radius = 0.06;
    }
    scene.append(s);
  };
  // A: in the chosen style, coloured by what became of each molecule
  auto add_a = [&](const desc::MoleculeImage &image,
                   const occ::tui::Color &colour) {
    auto [z, p] = image_atoms(a, image);
    p = (r.rotation * p).colwise() + r.translation;
    Scene s = occ::tui::atoms_scene(z, p, style);
    for (int i = 0; i < z.size(); i++)
      s.colors[i] = 0.65 * colour + 0.35 * occ::tui::element_color(z(i));
    for (auto &bond : s.bonds) {
      bond.color_a = 0.65 * colour + 0.35 * bond.color_a;
      bond.color_b = 0.65 * colour + 0.35 * bond.color_b;
    }
    scene.append(s);
  };
  add_b(r.candidate_central);
  for (const auto &m : r.matches)
    add_b(m.candidate_image);
  add_a(r.reference_central, reference_colour);
  for (const auto &m : r.matches)
    add_a(m.reference_image, !m.matched            ? unmatched_colour
                             : m.rmsd > loose_rmsd ? loose_colour
                                                   : matched_colour);
  const auto [z, p] = image_atoms(b, r.candidate_central);
  scene.origin = p.rowwise().mean();
  return scene;
}

} // namespace

CLI::App *add_compack_subcommand(CLI::App &app) {
  CLI::App *sub = app.add_subcommand(
      "compack", "compare crystal packings by overlaying coordination "
                 "clusters (COMPACK-style packing similarity)");
  auto config = std::make_shared<CompackConfig>();
  sub->add_option("structures", config->structure_filenames,
                  "crystal structures (cif, res/ins), every data block of a "
                  "CIF its own; the first is the reference")
      ->required();
  sub->add_option("--method", config->method,
                  "compack: as published (distances between molecules in "
                  "contact, within --distance-tolerance); rigid: every "
                  "molecule fitted to one rigid body (klasp); overlay: "
                  "per-molecule RMSD over each pair's own atoms (cebuns)")
      ->check(CLI::IsMember({"compack", "rigid", "overlay"}))
      ->capture_default_str();
  sub->add_option("-n,--neighbours", config->neighbours,
                  "molecules around the central one (COMPACK and Mercury use "
                  "15)")
      ->check(CLI::PositiveNumber)
      ->capture_default_str();
  sub->add_option("--tolerance", config->tolerance,
                  "rigid and overlay: per-molecule RMSD (Angstrom) within "
                  "which a neighbour matches")
      ->capture_default_str();
  sub->add_option("--distance-tolerance", config->distance_tolerance,
                  "compack: relative tolerance on intermolecular distances")
      ->capture_default_str();
  sub->add_option("--max-rmsd", config->max_rmsd,
                  "a full match is the same packing only at a cluster RMSD up "
                  "to this (Angstrom; 0: any)")
      ->capture_default_str();
  sub->add_option("--radius", config->radius,
                  "centroid search radius (Angstrom), widened as needed")
      ->capture_default_str();
  sub->add_flag("--all-atoms", config->all_atoms,
                "include hydrogens (by default only heavy atoms, unless they "
                "cannot fix a molecule's orientation)");
  sub->add_option("--inversion", config->inversion,
                  "overlays through an inversion: auto allows them when either "
                  "crystal has an improper symmetry operation")
      ->check(CLI::IsMember({"auto", "on", "off"}))
      ->capture_default_str();
  sub->add_flag("--matrix", config->matrix,
                "compare every pair, not only each against the first");
  sub->add_flag("--view", config->view,
                "browse the comparisons with the reference in the terminal "
                "viewer, each cluster overlaid on the reference's");
  sub->add_option("--style", config->style,
                  "with --view, how molecules are drawn (s cycles them)")
      ->check(CLI::IsMember({"ball-and-stick", "space-filling", "wireframe"}))
      ->capture_default_str();
  sub->add_option("--line-width", config->line_width,
                  "with --view, wireframe line width in half-block pixels "
                  "([ and ] adjust it)")
      ->check(CLI::Range(0.5, 8.0))
      ->capture_default_str();
  sub->add_flag("--blocks", config->blocks,
                "with --view, draw with half blocks rather than inline images");
  sub->add_option("--json", config->json_filename,
                  "write the comparisons to this JSON file");
  sub->fallthrough();
  sub->callback([config]() { run_compack_subcommand(*config); });
  return sub;
}

void run_compack_subcommand(CompackConfig const &config) {
  desc::PackingSimilarityOptions opts;
  opts.method = method_from(config.method);
  opts.n_neighbours = config.neighbours;
  opts.match_tolerance = config.tolerance;
  opts.distance_tolerance = config.distance_tolerance;
  opts.max_rmsd = config.max_rmsd;
  opts.radius = config.radius;
  opts.heavy_only = !config.all_atoms;

  // the first structure is the reference: it makes the comparer
  std::optional<desc::PackingComparer> comparer;
  auto make_comparer = [&](const Crystal &first) -> desc::PackingComparer & {
    if (!comparer)
      comparer.emplace(first, opts);
    return *comparer;
  };
  auto inversion = [&](const desc::PreparedPacking &a,
                       const desc::PreparedPacking &b) {
    if (config.inversion == "auto")
      return a.improper_symmetry() || b.improper_symmetry();
    return config.inversion == "on";
  };
  auto compare = [&](const Entry &a, const Entry &b) {
    Outcome out;
    if (!a.error.empty() || !b.error.empty()) {
      out.error = !a.error.empty() ? a.error : b.error;
      return out;
    }
    try {
      out.result = comparer->compare(a.prepared, b.prepared,
                                     inversion(a.prepared, b.prepared));
    } catch (const std::exception &e) {
      out.error = e.what();
    }
    return out;
  };

  nlohmann::json doc;
  doc["method"] = config.method;
  doc["n_neighbours"] = config.neighbours;
  auto record = [&](const Entry &a, const Entry &b, const Outcome &o) {
    if (config.json_filename.empty())
      return;
    auto j = to_json(o);
    j["a"] = a.name;
    j["b"] = b.name;
    doc["comparisons"].push_back(std::move(j));
  };

  std::optional<Entry> reference;
  std::vector<Entry> entries; // all of them for a matrix, else none kept
  size_t n = 0;
  std::optional<Outcome> only;         // the comparison, when there are two
  std::vector<occ::tui::Frame> frames; // for --view
  auto view_frame = [&](const Entry &b, const Outcome &o) {
    if (!o.error.empty() || !o.result.valid || !b.crystal)
      return;
    const auto &r = o.result;
    occ::tui::Frame f;
    f.title = b.name;
    f.source = reference->name;
    f.summary = fmt::format("{}/{}", r.n_matched, r.n_neighbours);
    f.detail =
        fmt::format("{} of {} neighbours of {} matched   RMSD {:.3f} Å{}{}",
                    r.n_matched, r.n_neighbours, reference->name, r.rmsd,
                    r.inverted ? "   through an inversion" : "",
                    r.same_packing ? "   same packing" : "");
    f.make_scene = [a = reference->crystal, c = b.crystal,
                    r](occ::tui::Style style) {
      return overlay_scene(*a, *c, r, style);
    };
    f.legend = {{"centre", reference_colour},
                {"match", matched_colour},
                {"loose", loose_colour},
                {"miss", unmatched_colour},
                {"this", candidate_colour}};
    frames.push_back(std::move(f));
  };
  for_each_structure(
      config.structure_filenames, make_comparer,
      [&](Entry &&e) {
        n++;
        if (!config.json_filename.empty())
          doc["structures"].push_back(e.name);
        if (!reference) {
          reference = e;
          if (config.view && e.crystal) {
            occ::tui::Frame f;
            f.title = e.name;
            f.label = "reference";
            f.summary = "ref";
            f.crystal = *e.crystal;
            frames.push_back(std::move(f));
          }
          occ::log::info("packing similarity ({}, {} neighbours), "
                         "reference {}",
                         config.method, config.neighbours, e.name);
          if (config.matrix)
            entries.push_back(std::move(e));
          return;
        }
        // stream the comparison against the reference
        const auto o = compare(*reference, e);
        if (config.view)
          view_frame(e, o);
        occ::log::info("  {:<40s} {}", e.name, summary(o));
        record(*reference, e, o);
        if (n == 2)
          only = o;
        else
          only.reset();
        if (config.matrix)
          entries.push_back(std::move(e));
      },
      config.view);
  if (n < 2)
    throw std::runtime_error("compack needs at least two crystal structures");

  if (only && only->error.empty()) {
    occ::log::info("reference neighbour  candidate  rmsd     matched");
    for (const auto &m : only->result.matches)
      occ::log::info("  {:>17d}  {:>9d}  {:7.4f}  {}", m.reference, m.candidate,
                     m.rmsd, m.matched ? "yes" : "no");
  }

  if (config.matrix) {
    // every pair once, A's clusters on B's, i < j; only the same-packing
    // pairs are kept (and the counts, for a matrix small enough to print)
    constexpr size_t max_printed = 100;
    const bool print = n <= max_printed;
    std::vector<std::vector<int>> matched(print ? n : 0,
                                          std::vector<int>(print ? n : 0, 0));
    occ::parallel::thread_local_storage<std::vector<std::pair<size_t, size_t>>>
        same_local;
    occ::core::ProgressTracker progress((n - 1) * (n - 2) / 2,
                                        "comparing every pair");
    occ::parallel::parallel_for(size_t(0), n, [&](size_t i) {
      if (i == 0)
        return; // compared against the reference while reading
      auto &same = same_local.local();
      for (size_t j = i + 1; j < n; j++) {
        const auto o = compare(entries[i], entries[j]);
        if (print)
          matched[i][j] = matched[j][i] =
              o.error.empty() ? o.result.n_matched : -1;
        if (o.error.empty() && o.result.same_packing)
          same.push_back({i, j});
      }
      progress.increment(n - 1 - i);
    });
    progress.clear();
    // the reference's row, again: cheap next to the rest
    for (size_t j = 1; j < n; j++) {
      const auto o = compare(entries[0], entries[j]);
      if (print)
        matched[0][j] = matched[j][0] =
            o.error.empty() ? o.result.n_matched : -1;
      if (o.error.empty() && o.result.same_packing)
        same_local.local().push_back({0, j});
    }

    std::vector<size_t> group(n);
    for (size_t i = 0; i < n; i++)
      group[i] = i;
    auto root = [&](size_t i) {
      while (group[i] != i)
        i = group[i] = group[group[i]];
      return i;
    };
    size_t n_same = 0;
    for (const auto &same : same_local)
      for (const auto &[i, j] : same) {
        group[root(j)] = root(i);
        n_same++;
      }
    if (print) {
      occ::log::info("n matched out of {}:", config.neighbours);
      for (size_t i = 0; i < n; i++) {
        std::string row;
        for (size_t j = 0; j < n; j++)
          row +=
              fmt::format(" {:3d}", i == j ? config.neighbours : matched[i][j]);
        occ::log::info("{}   {}", row, entries[i].name);
      }
    }
    std::map<size_t, std::vector<std::string>> groups;
    for (size_t i = 0; i < n; i++)
      groups[root(i)].push_back(entries[i].name);
    occ::log::info("{} pairs compared, {} the same packing: {} distinct "
                   "packing{} among {} structures:",
                   n * (n - 1) / 2, n_same, groups.size(),
                   groups.size() == 1 ? "" : "s", n);
    for (const auto &[_, names] : groups)
      if (names.size() > 1)
        occ::log::info("  {}", fmt::format("{}", fmt::join(names, ", ")));
    if (!config.json_filename.empty())
      for (const auto &[_, names] : groups)
        doc["groups"].push_back(names);
  }

  if (!config.json_filename.empty()) {
    std::ofstream(config.json_filename) << doc.dump(2) << '\n';
    occ::log::info("comparisons written to {}", config.json_filename);
  }
  if (config.view) {
    if (frames.size() < 2)
      throw std::runtime_error("nothing to view: no comparison succeeded");
    occ::tui::ViewerOptions vo;
    vo.terminal = occ::tui::Terminal::detect(!config.blocks);
    vo.style = config.style == "wireframe" ? occ::tui::Style::Wireframe
               : config.style == "space-filling"
                   ? occ::tui::Style::SpaceFilling
                   : occ::tui::Style::BallAndStick;
    vo.line_width = config.line_width;
    occ::tui::run_viewer(std::move(frames), vo);
  }
}

} // namespace occ::main
