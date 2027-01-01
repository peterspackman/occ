#include <CLI/App.hpp>
#include <algorithm>
#include <occ/core/bondgraph.h>
#include <occ/core/element.h>
#include <occ/core/log.h>
#include <occ/core/parallel.h>
#include <occ/core/timings.h>
#include <occ/core/version.h>
#include <occ/main/version.h>
#include <occ/main/occ_cg.h>
#include <occ/main/occ_compack.h>
#include <occ/main/occ_cube.h>
#include <occ/main/occ_describe.h>
#include <occ/main/occ_dimers.h>
#include <occ/main/occ_dma.h>
#include <occ/main/occ_elastic.h>
#include <occ/main/occ_elastic_fit.h>
#include <occ/main/occ_elat.h>
#include <occ/main/occ_embed.h>
#include <occ/main/occ_isosurface.h>
#ifdef OCC_HAVE_LUA
#include <occ/main/occ_lua.h>
#endif
#include <occ/main/occ_pair.h>
#include <occ/main/occ_ropt.h>
#include <occ/main/occ_scf.h>
#include <occ/main/occ_cosmors.h>
#include <occ/main/occ_surface_cuts.h>
#include <occ/main/occ_tb.h>
#include <occ/main/occ_view.h>
#include <occ/qm/integral_backend.h>

int main(int argc, char *argv[]) {
  occ::timing::start(occ::timing::category::global);
  occ::timing::start(occ::timing::category::io);
  occ::log::set_log_level(2);

  CLI::App app("occ - A program for quantum chemistry");
  app.allow_config_extras(CLI::config_extras_mode::error);
  app.set_config("--config", "occ_input.toml",
                 "Read configuration from an ini or TOML file", false);

  app.set_help_all_flag("--help-all", "Show help for all sub commands");
  app.set_version_flag("--version",
                       fmt::format("occ {}", occ::version_string()));

  auto *threads_option = app.add_option_function<int>(
      "--threads",
      [](int num_threads) {
        occ::parallel::set_num_threads(std::max(1, num_threads));
      },
      "number of threads");
  threads_option->default_val(1);
  threads_option->run_callback_for_default();
  threads_option->force_callback();

  app.add_option_function<std::string>(
         "--integrals",
         [](const std::string &name) {
           occ::qm::set_integral_library(
               occ::qm::integral_library_from_name(name));
         },
         "integral library (if occ was built with it): libcint (default), "
         "emint or emint-gpu")
      ->option_text("libcint|emint|emint-gpu");

  // logging verbosity
  auto *verbosity_option = app.add_flag_function(
      "--verbosity{2}",
      [](int verbosity) { occ::log::set_log_level(verbosity); },
      "logging verbosity {0=silent,1=minimal,2=normal,3=verbose,4=debug}");
  verbosity_option->default_val(2);
  verbosity_option->run_callback_for_default();
  verbosity_option->force_callback();

  // the version header and the timing footer: off for output meant to be
  // read as it is (e.g. a picture), or on request
  bool banner = true;
  auto *banner_option =
      app.add_flag("--no-banner{false},--banner{true}", banner,
                   "print the version header and the timings at exit");

  // covalent bond tolerance: added to the sum of covalent radii (in Angstrom)
  // when assigning connectivity during automatic bond detection
  app.add_option("--bond-tolerance,--bond_tolerance",
                 occ::core::covalent_bond_tolerance,
                 "covalent bond tolerance in Angstrom, added to the sum of "
                 "covalent radii when assigning bonds")
      ->capture_default_str();

  // elements that never take part in automatic bond detection
  app.add_option_function<std::vector<std::string>>(
         "--no-bonds,--no_bonds",
         [](const std::vector<std::string> &symbols) {
           for (const auto &symbol : symbols) {
             const int z = occ::core::Element(symbol, true).atomic_number();
             if (z < 1)
               throw CLI::ValidationError(
                   "--no-bonds", fmt::format("unknown element '{}'", symbol));
             occ::core::elements_without_bonds.push_back(z);
           }
         },
         "elements excluded from automatic bond detection, e.g. Ca for "
         "calcite (Ca2+ and CO3^2- units)")
      ->delimiter(',');

  // add all the subcommands here
  auto *cg = occ::main::add_cg_subcommand(app);
  auto *compack = occ::main::add_compack_subcommand(app);
  auto *cube = occ::main::add_cube_subcommand(app);
  auto *describe = occ::main::add_describe_subcommand(app);
  auto *cosmors = occ::main::add_cosmors_subcommand(app);
  auto *dimers = occ::main::add_dimers_subcommand(app);
  auto *dma = occ::main::add_dma_subcommand(app);
  auto *elastic = occ::main::add_elastic_subcommand(app);
  auto *elat = occ::main::add_elat_subcommand(app);
  auto *elastic_fit = occ::main::add_elastic_fit_subcommand(app);
  auto *embed = occ::main::add_embed_subcommand(app);
  auto *iso = occ::main::add_isosurface_subcommand(app);
#ifdef OCC_HAVE_LUA
  auto *lua = occ::main::add_lua_subcommand(app);
#endif
  auto *pair = occ::main::add_pair_subcommand(app);
  auto *ropt = occ::main::add_ropt_subcommand(app);
  auto *scf = occ::main::add_scf_subcommand(app);
  auto *cuts = occ::main::add_surface_cuts_subcommand(app);
  auto *tb = occ::main::add_tb_subcommand(app);
  auto *view = occ::main::add_view_subcommand(app);

  // ensure we have a subcommand
  app.require_subcommand();

  // subcommands whose output is the point, with nothing around it
#ifdef OCC_HAVE_LUA
  const std::vector<CLI::App *> without_banner{view, lua};
#else
  const std::vector<CLI::App *> without_banner{view};
#endif
  auto show_banner = [&] {
    if (banner_option->count() > 0)
      return banner;
    return std::none_of(without_banner.begin(), without_banner.end(),
                        [](CLI::App *s) { return s->parsed(); });
  };

  // identify the build in every log, so any output can be traced to a commit
  app.parse_complete_callback([&] {
    occ::main::set_header_enabled(show_banner());
    if (show_banner())
      occ::log::info("occ {}", occ::version_string());
  });

  constexpr auto *error_format = "exception:\n    {}\nterminating program.\n";
  try {
    CLI11_PARSE(app, argc, argv);
  } catch (const char *ex) {
    occ::log::error(error_format, ex);
    spdlog::dump_backtrace();
    return 1;
  } catch (std::string &ex) {
    occ::log::error(error_format, ex);
    spdlog::dump_backtrace();
    return 1;
  } catch (std::exception &ex) {
    occ::log::error(error_format, ex.what());
    spdlog::dump_backtrace();
    return 1;
  } catch (...) {
    occ::log::error("Exception:\n- Unknown...\n");
    spdlog::dump_backtrace();
    return 1;
  }

  occ::timing::stop(occ::timing::global);
  if (show_banner()) {
    occ::timing::print_timings();
    occ::log::info("A job well done");
  }
  // flush all FILE* streams before closing
  std::fflush(nullptr);
  return 0;
}
