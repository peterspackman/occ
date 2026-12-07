add_subdirectory(3rdparty)
add_subdirectory(ints)
add_subdirectory(core)
add_subdirectory(disp)
add_subdirectory(crystal)
add_subdirectory(dma)
add_subdirectory(mults)
add_subdirectory(desxff)
add_subdirectory(interaction)
add_subdirectory(geometry)
add_subdirectory(gto)
add_subdirectory(io)
add_subdirectory(elastic_fit)
add_subdirectory(qm)
add_subdirectory(qm/correlation)
add_subdirectory(qm/cc)
add_subdirectory(numint)
add_subdirectory(dft)
add_subdirectory(sht)
add_subdirectory(slater)
add_subdirectory(descriptors)
add_subdirectory(tui)
add_subdirectory(solvent)
add_subdirectory(xdm)
add_subdirectory(xtb)
add_subdirectory(cg)
add_subdirectory(opt)
add_subdirectory(driver)

add_subdirectory(isosurface)

if("${WITH_LUA_BINDINGS}")
    add_subdirectory(lua)
endif()

add_subdirectory(main)

if("${WITH_PYTHON_BINDINGS}")

# Include Python bindings utilities
include(PythonBindings)

set(PYTHON_BINDING_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/python/cg_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/core_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/correlation_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/crystal_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/descriptors_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/dft_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/dma_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/isosurface_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/interaction_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/opt_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/qm_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/mults_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/numint_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/slater_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/solvent_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/xtb_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/occpy.cpp"
)

nanobind_add_module(_occpy
    NB_STATIC
    LTO
    STABLE_ABI
    ${PYTHON_BINDING_SOURCES}
)

target_include_directories(_occpy PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/python"
)

target_compile_definitions(_occpy PRIVATE VERSION_INFO=${PROJECT_VERSION})
target_compile_features(_occpy PUBLIC cxx_std_20)
target_link_libraries(_occpy PUBLIC
    occ_main
    occ_opt
    occ_descriptors
    occ_xtb
)

install(TARGETS _occpy LIBRARY DESTINATION occpy)

# Generate Python stub files for type hints and documentation
add_nanobind_stubs(_occpy _occpy ${CMAKE_CURRENT_BINARY_DIR}/stubs)

endif()

# JavaScript/WASM bindings for Emscripten
if(ENABLE_JS_BINDINGS)

set(JS_BINDING_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/js/cg_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/solvent_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/core_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/correlation_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/qm_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/dft_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/opt_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/isosurface_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/cube_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/crystal_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/descriptors_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/dma_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/volume_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/mults_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/js/xtb_bindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/occjs.cpp"
)

add_executable(occjs ${JS_BINDING_SOURCES})

target_include_directories(occjs PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/js"
)

target_compile_definitions(occjs PRIVATE VERSION_INFO=${PROJECT_VERSION})
target_compile_features(occjs PUBLIC cxx_std_20)
target_compile_options(occjs PRIVATE -fexceptions -pthread)

# Link against the core OCC libraries
target_link_libraries(occjs PUBLIC
    occ_core
    occ_qm
    occ_gto
    occ_io
    occ_dft
    occ_dma
    occ_driver
    occ_isosurface
    occ_opt
    occ_mults
    occ_main
    occ_descriptors
    occ_xtb
)

# Emscripten-specific linker flags for JavaScript bindings
# Note: static_partitioner in XDM code avoids Firefox WASM threading issues
# MALLOC=mimalloc: the default allocator takes one lock per allocation, which
# serialises the threaded grid code -- urea B3LYP/6-31G(d,p) went 4.1 s -> 1.8 s
# at 4 threads (1 thread unchanged, energy to 6e-10 Ha, +0.5% wasm size).
set_target_properties(occjs PROPERTIES
    LINK_FLAGS "-s MODULARIZE=1 -s EXPORT_NAME='createOccModule' -s EXPORT_ES6=1 -s ENVIRONMENT='web,worker,node' -s ALLOW_MEMORY_GROWTH=1 -s MAXIMUM_MEMORY=4GB -s STACK_SIZE=8MB -s MALLOC=mimalloc -s DISABLE_EXCEPTION_CATCHING=0 -s EXPORT_EXCEPTION_HANDLING_HELPERS=1 -fexceptions -pthread --bind -s EXPORTED_RUNTIME_METHODS=['FS'] --preload-file ${CMAKE_SOURCE_DIR}/share@/"
)

# Set output file extension
set_target_properties(occjs PROPERTIES SUFFIX ".js")

# WASM executable version of occ CLI (standalone, non-modularized)
add_executable(occ.wasm "${CMAKE_CURRENT_SOURCE_DIR}/main/occ.cpp")

target_compile_features(occ.wasm PUBLIC cxx_std_20)
target_compile_options(occ.wasm PRIVATE -O3 -DNDEBUG -fexceptions -pthread)

target_link_libraries(occ.wasm PUBLIC
    occ_main
)

# Emscripten-specific linker flags for CLI executable (matching occjs for
# performance, including MALLOC=mimalloc).
# PROXY_TO_PTHREAD runs main() on a worker thread. On the JS thread, main()
# never services the thread creations oneTBB's workers request, so any run
# with 6 or more threads silently ran serially. The module then behaves like
# an executable: EXIT_RUNTIME=1 flushes, runs destructors and stops every
# thread when main() returns, and reports the status through Module.onExit.
# One module per command; Module.runMain (main/occ_wasm_post.js) wraps that
# as a promise, since callMain now returns before main() has started.
# MODULARIZE + EXPORT_ES6: consumers instantiate with `createOccCliModule({...})`
# (works identically in node, browser and workers — no global `Module` injection).
# -lnodefs.js lets the node CLI wrapper mount the real filesystem.
set_target_properties(occ.wasm PROPERTIES
    LINK_FLAGS "-O3 -DNDEBUG -flto -s MODULARIZE=1 -s EXPORT_NAME='createOccCliModule' -s EXPORT_ES6=1 -s ENVIRONMENT='web,worker,node' -s ALLOW_MEMORY_GROWTH=1 -s MAXIMUM_MEMORY=4GB -s STACK_SIZE=8MB -s MALLOC=mimalloc -s DISABLE_EXCEPTION_CATCHING=0 -fexceptions -pthread -s EXIT_RUNTIME=1 -s PROXY_TO_PTHREAD=1 -s INVOKE_RUN=0 -s FORCE_FILESYSTEM=1 -s EXPORTED_RUNTIME_METHODS=['callMain','FS','ENV'] -lnodefs.js --preload-file ${CMAKE_SOURCE_DIR}/share@/ --post-js ${CMAKE_CURRENT_SOURCE_DIR}/main/occ_wasm_post.js -s ASSERTIONS=0"
)

set_property(TARGET occ.wasm APPEND PROPERTY LINK_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/main/occ_wasm_post.js")

# Set output file extension (will generate occ.js and occ.wasm)
set_target_properties(occ.wasm PROPERTIES OUTPUT_NAME "occ" SUFFIX ".js")

endif()
