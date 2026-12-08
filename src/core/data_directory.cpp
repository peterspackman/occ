#include <cstdlib>
#include <filesystem>
#include <occ/core/data_directory.h>
#include <string>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace occ {

namespace fs = std::filesystem;

namespace {
std::string data_directory_override{""};

// The running executable, or empty when it cannot be found.
fs::path executable_path() {
#if defined(__EMSCRIPTEN__)
  return {};
#elif defined(_WIN32)
  char buffer[MAX_PATH];
  const DWORD n = GetModuleFileNameA(nullptr, buffer, MAX_PATH);
  return n > 0 && n < MAX_PATH ? fs::path(std::string(buffer, n)) : fs::path{};
#elif defined(__APPLE__)
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::string buffer(size, '\0');
  if (_NSGetExecutablePath(buffer.data(), &size) != 0)
    return {};
  std::error_code ec;
  auto p = fs::canonical(buffer.c_str(), ec);
  return ec ? fs::path{} : p;
#else
  std::error_code ec;
  auto p = fs::read_symlink("/proc/self/exe", ec);
  return ec ? fs::path{} : p;
#endif
}

bool looks_like_data_directory(const fs::path &p) {
  std::error_code ec;
  return fs::is_directory(p / "basis", ec);
}

// Without OCC_DATA_PATH: the installed layout beside the executable
// (<prefix>/bin/occ and <prefix>/share/occ), then the install prefix the
// library was built for.
const std::string &default_data_directory() {
  static const std::string result = [] {
    if (const auto exe = executable_path(); !exe.empty()) {
      const auto prefix = exe.parent_path().parent_path();
      for (const auto &candidate : {prefix / "share" / "occ", prefix / "share"})
        if (looks_like_data_directory(candidate))
          return candidate.string();
    }
#ifdef OCC_INSTALL_DATADIR
    if (looks_like_data_directory(OCC_INSTALL_DATADIR))
      return std::string(OCC_INSTALL_DATADIR);
#endif
    return std::string{};
  }();
  return result;
}
} // namespace

void set_data_directory(const std::string &s) { data_directory_override = s; }

const char *get_data_directory() {
  if (!data_directory_override.empty())
    return data_directory_override.c_str();
  if (const char *env = std::getenv("OCC_DATA_PATH"))
    return env;
  const auto &fallback = default_data_directory();
  return fallback.empty() ? nullptr : fallback.c_str();
}

} // namespace occ
