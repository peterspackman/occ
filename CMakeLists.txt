cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

set(PROJECT_VERSION_MAJOR "0")
set(PROJECT_VERSION_MINOR "10")
set(PROJECT_VERSION_PATCH "1")

project(
    occ
    VERSION
        "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}.${PROJECT_VERSION_PATCH}"
    LANGUAGES CXX C
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(PROJECT_SOURCE_DIR STREQUAL PROJECT_BINARY_DIR)
    message(
        FATAL_ERROR
        "In-source builds are not supported. Please make a new directory (i.e. build directory) and run cmake from there."
    )
endif()

# The integral kernels are written with GCC/Clang vector extensions (AVX2,
# AVX-512 and NEON from one source); on Windows use clang-cl or MinGW GCC.
if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "occ needs GCC or Clang (clang-cl on Windows), not MSVC cl")
endif()

set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# Emit compile_commands.json so clangd/IDE tooling sees our include paths and
# compile flags. Only when occ is the top-level project (don't override a
# parent that embeds occ via add_subdirectory/FetchContent).
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

if(SKBUILD)
    set(WITH_PYTHON_BINDINGS ON)
endif()

# Build acceleration options
option(WITH_CCACHE "Use ccache for faster clean rebuilds (if available)" ON)
option(
    WITH_UNITY_BUILD
    "Enable unity builds (faster clean builds, slower incremental)"
    OFF
)

option(
    BUILD_UNIFIED_LIB
    "Enable unified lib, also allows third party installs"
    OFF
)

# lld is faster on Linux but incompatible with Apple clang on macOS
if(NOT APPLE)
    option(WITH_LLD "Use lld linker for faster linking (if available)" ON)
else()
    option(WITH_LLD "Use lld linker for faster linking (if available)" OFF)
endif()

option(USE_SYSTEM_LIBCINT "Use libcint installed on system" OFF)
# Integrals from emint, chosen at run time (--integrals emint). Needs cargo to
# build and libLLVM to run; Linux on x86-64 only.
option(OCC_USE_EMINT "Include the emint integral library" OFF)
set(OCC_EMINT_DIR "" CACHE PATH "Local emint source tree, instead of fetching it")
set(OCC_EMINT_GIT_TAG "55a7417" CACHE STRING "emint commit to fetch")
if(WITH_CCACHE)
    find_program(CCACHE_PROGRAM ccache)
    if(CCACHE_PROGRAM)
        message(STATUS "Using ccache: ${CCACHE_PROGRAM}")
        set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
        set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    endif()
endif()

if(WITH_LLD)
    find_program(LLD_PROGRAM lld)
    if(LLD_PROGRAM)
        message(STATUS "Using lld linker: ${LLD_PROGRAM}")
        add_link_options("-fuse-ld=lld")
    endif()
endif()

if(WITH_UNITY_BUILD)
    message(STATUS "Unity builds enabled")
    set(CMAKE_UNITY_BUILD ON)
    set(CMAKE_UNITY_BUILD_BATCH_SIZE 8)
endif()

if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
    include(CTest)
    option(BUILD_FPIC "Build with position independent code" OFF)
    option(BUILD_SHARED_LIBS "Build shared libraries" OFF)
    option(WITH_CLANG_TIDY "Enable clang tidy" OFF)
    option(WITH_PYTHON_BINDINGS "Build python bindings" OFF)
    option(
        WITH_LUA_BINDINGS
        "Build Lua bindings and the `occ lua` subcommand"
        ON
    )
    option(WITH_TBLITE "Include the tblite API in the build" OFF)
    option(BUILD_DOCS "Build documentation using Doxygen" OFF)
    option(USE_MLX "Use Apple MLX library for GPU offloading (WIP)" OFF)
    option(USE_SYSTEM_LIBXC "Use LibXC installed on system" OFF)
    # On Apple, default to the system BLAS (Accelerate): it is always present
    # and its threaded dgemm (AMX on Apple Silicon) accelerates Eigen via
    # EIGEN_USE_BLAS -- big win for the coupled-cluster GEMMs. Opt-in elsewhere.
    if(APPLE)
        option(USE_SYSTEM_BLAS "Use BLAS/LAPACK installed on system" ON)
    else()
        option(USE_SYSTEM_BLAS "Use BLAS/LAPACK installed on system" OFF)
    endif()
    # LAPACK for the symmetric eigensolver (occ::core::eigh) alone: unlike
    # USE_SYSTEM_BLAS it leaves Eigen's own products, which run inside TBB
    # tasks, off the (possibly threaded) library. Accelerate ships LAPACK.
    if(APPLE AND USE_SYSTEM_BLAS)
        option(USE_SYSTEM_LAPACK "Use the system LAPACK for symmetric eigensolves" ON)
    else()
        option(USE_SYSTEM_LAPACK "Use the system LAPACK for symmetric eigensolves" OFF)
    endif()
    option(USE_SYSTEM_EIGEN "Use EIGEN installed on system" OFF)
    option(USE_SYSTEM_TBB "Use TBB installed on system" OFF)
    option(USE_QCINT "Use SIMD optimised qcint rather than libcint" OFF)
    option(GG_NO_PRAGMA "Define the __GG_NO_PRAGMA macro" OFF)
    option(EMSCRIPTEN "Using emscripten" OFF)
    option(
        ENABLE_JS_BINDINGS
        "Build JavaScript/WASM bindings using Emscripten"
        OFF
    )
    # Off by default so a plain build runs on any CPU of its architecture.
    # ON compiles occ and its dependencies for the build machine
    # (-march=native); for a specific target instead, leave this OFF and pass
    # e.g. -DCMAKE_CXX_FLAGS="-march=x86-64-v3".
    option(ENABLE_HOST_OPT "Compile occ and its dependencies for the build machine (-march=native)" OFF)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE
            Release
            CACHE STRING
            "Choose the type of build."
            FORCE
        )
        set_property(
            CACHE CMAKE_BUILD_TYPE
            PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo"
        )
    endif()
endif()

if(WIN32)
    add_compile_definitions(NOMINMAX)
endif()

if("${WITH_PYTHON_BINDINGS}")
    find_package(
        Python
        REQUIRED
        COMPONENTS Interpreter Development.Module
        OPTIONAL_COMPONENTS Development.SABIModule
    )
    message(
        STATUS
        "Enabled python bindings, setting CMAKE_POSITION_INDEPENDENT_CODE globally"
    )
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# Whether static targets need position-independent code: required both for the
# python module (a shared object) and for shared-library builds (static deps
# get linked into shared occ libraries). Individual static third-party deps and
# our own explicitly-static targets key their PIC setting off this.
set(OCC_ENABLE_PIC OFF)
if(WITH_PYTHON_BINDINGS OR BUILD_SHARED_LIBS)
    set(OCC_ENABLE_PIC ON)
endif()

if("${USE_OPENMP}")
    find_package(OpenMP)
    if(NOT "${OpenMP_FOUND}")
        message(STATUS "Could not find OpenMP, building without")
        set(USE_OPENMP OFF)
    endif()
endif()

find_package(Threads REQUIRED)

if("${USE_SYSTEM_EIGEN}")
    find_package(Eigen3 CONFIG REQUIRED)
endif()

if("${USE_SYSTEM_BLAS}")
    find_package(BLAS REQUIRED)
endif()

if("${USE_SYSTEM_LAPACK}")
    find_package(LAPACK REQUIRED)
endif()

if("${USE_SYSTEM_TBB}" AND NOT EMSCRIPTEN)
    find_package(TBB CONFIG REQUIRED)
endif()

if(${EMSCRIPTEN})
    message(STATUS "Emscripten build flags")
    # Disable system TBB for Emscripten builds (we'll use the built-in one)
    set(USE_SYSTEM_TBB
        OFF
        CACHE BOOL
        "System TBB is disabled for Emscripten builds"
        FORCE
    )
    # The `occ lua` subcommand is a native concept; embedding Lua under wasm
    # would work but adds binary weight for no real use case.
    set(WITH_LUA_BINDINGS
        OFF
        CACHE BOOL
        "Lua bindings are disabled for Emscripten builds"
        FORCE
    )

    # Set Emscripten-specific compile flags (serial build). -fexceptions for
    # everything, not just the bindings: Emscripten compiles without exception
    # support by default, so a throw inside the library aborts the module
    # instead of reaching its catch (or the bindings' error handling).
    add_compile_options(
        -Wno-unused-command-line-argument
        -matomics
        -mbulk-memory
        -fexceptions
    )

    # Set Emscripten-specific linker flags
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -s NO_EXIT_RUNTIME=1")
    set(CMAKE_EXE_LINKER_FLAGS
        "${CMAKE_EXE_LINKER_FLAGS} -s ALLOW_MEMORY_GROWTH=1"
    )
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -s STACK_SIZE=5MB")
    message(STATUS "${CMAKE_EXE_LINKER_FLAGS}")
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/CPM.cmake")

# Host optimisation reaches occ's own code too, not only the dependencies that
# take their own flag (libxc's XHOST and similar).
if(ENABLE_HOST_OPT AND NOT EMSCRIPTEN AND NOT MSVC)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=native" OCC_HAS_MARCH_NATIVE)
    check_cxx_compiler_flag("-mcpu=native" OCC_HAS_MCPU_NATIVE)
    if(OCC_HAS_MARCH_NATIVE)
        add_compile_options(-march=native)
    elseif(OCC_HAS_MCPU_NATIVE)
        add_compile_options(-mcpu=native)
    endif()
endif()

# don't use install commands from third party
if(BUILD_UNIFIED_LIB)
    add_subdirectory(3rdparty)
    add_subdirectory(libocc)
else()
    add_subdirectory(3rdparty EXCLUDE_FROM_ALL)
endif()
if(OCC_USE_EMINT)
    set(EMINT_BUILD_STATIC ON CACHE BOOL "" FORCE)
    if(OCC_EMINT_DIR)
        add_subdirectory("${OCC_EMINT_DIR}" emint EXCLUDE_FROM_ALL)
    else()
        CPMAddPackage(
            NAME emint
            GITHUB_REPOSITORY "peterspackman/emint"
            GIT_TAG "${OCC_EMINT_GIT_TAG}"
            EXCLUDE_FROM_ALL YES
        )
    endif()
endif()
add_subdirectory(include)
add_subdirectory(src)

if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME AND BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()

if("${WITH_CLANG_TIDY}")
    set(CMAKE_CXX_CLANG_TIDY
        "clang-tidy;clang-diagnostic-*,clang-analyzer-*,-*,bugprone*,modernize*,performance*,-modernize-pass-by-value,-modernize-use-auto,-modernize-use-using"
    )
endif()

if(${BUILD_DOCS})
    find_package(Doxygen)
    if(DOXYGEN_FOUND)
        set(DOXYGEN_IN "${CMAKE_CURRENT_SOURCE_DIR}/docs/Doxyfile.in")
        set(DOXYGEN_OUT "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile.out")
        configure_file(${DOXYGEN_IN} ${DOXYGEN_OUT} @ONLY)
        message(STATUS "Start building documentation with Doxygen")
        add_custom_target(
            docs
            COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_OUT}
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            COMMENT "Generating documentation with Doxygen"
            VERBATIM
        )
    else(DOXYGEN_FOUND)
        message(STATUS "Doxygen must be installed to generate documentation")
    endif(DOXYGEN_FOUND)
endif()

include(GNUInstallDirs)
include(InstallRequiredSystemLibraries)
install(
    TARGETS occ
    EXPORT occ-targets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY share/basis DESTINATION "share/occ")
install(DIRECTORY share/solvent DESTINATION "share/occ")
install(DIRECTORY share/methods DESTINATION "share/occ")
install(DIRECTORY share/xtb DESTINATION "share/occ")
install(DIRECTORY share/dftd4 DESTINATION "share/occ")
install(DIRECTORY share/dftd3 DESTINATION "share/occ")

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FixBundle.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/cmake/FixBundle.cmake"
    @ONLY
)

include(Packing)
