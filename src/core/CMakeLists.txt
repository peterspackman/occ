# version + git commit, regenerated on every build (see cmake/BuildInfo.cmake)
set(OCC_BUILD_INFO_CPP "${CMAKE_CURRENT_BINARY_DIR}/build_info.cpp")
set(OCC_BUILD_INFO_ARGS
    -DSRC_DIR=${PROJECT_SOURCE_DIR}
    -DOCC_VERSION=${PROJECT_VERSION}
    -DTEMPLATE=${CMAKE_CURRENT_SOURCE_DIR}/build_info.cpp.in
    -DOUT=${OCC_BUILD_INFO_CPP}
    -P ${PROJECT_SOURCE_DIR}/cmake/BuildInfo.cmake
)
execute_process(COMMAND ${CMAKE_COMMAND} ${OCC_BUILD_INFO_ARGS})
add_custom_target(occ_build_info
    COMMAND ${CMAKE_COMMAND} ${OCC_BUILD_INFO_ARGS}
    BYPRODUCTS ${OCC_BUILD_INFO_CPP}
    COMMENT "Recording occ version and git commit"
)

add_library(
    occ_core_obj
    OBJECT
    "${CMAKE_CURRENT_SOURCE_DIR}/combinations.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/conditioning_orthogonalizer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/data_directory.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/diis.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/dimer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/eem.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/eigh.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/graph_isomorphism.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/linear_assignment.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/eeq.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/elastic_tensor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/element.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/energy_components.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fraction.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/gensqrtinv.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/kabsch.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/kalman_estimator.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/inertia_tensor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/linear_algebra.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/log.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/meshgrid.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/molecule.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/molecular_axis.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/molecular_symmetry.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/multipole.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/optimize.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/parallel.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/point_group.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/progress.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/quasirandom.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/table.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/timings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/vibration.cpp"
    ${OCC_BUILD_INFO_CPP}
    ${OCC_CORE_INCLUDE_FILES}
)
add_dependencies(occ_core_obj occ_build_info)
# where `make install` puts the data, the last place occ looks for it
target_compile_definitions(occ_core_obj PRIVATE
    OCC_INSTALL_DATADIR="${CMAKE_INSTALL_PREFIX}/share/occ")
add_library(occ_core $<TARGET_OBJECTS:occ_core_obj>)
target_include_directories(occ_core_obj PUBLIC ${OCC_INCLUDE_DIR})

if("${USE_SYSTEM_BLAS}")
    target_link_libraries(occ_core_obj PUBLIC ${BLAS_LIBRARIES})
    target_compile_definitions(occ_core_obj PUBLIC EIGEN_USE_BLAS)
endif()

if("${USE_SYSTEM_LAPACK}")
    target_link_libraries(occ_core_obj PUBLIC ${LAPACK_LIBRARIES})
    target_compile_definitions(occ_core_obj PUBLIC OCC_HAVE_LAPACK)
endif()

if("${USE_OPENMP}")
    target_link_libraries(occ_core_obj PUBLIC OpenMP::OpenMP_CXX)
endif()

target_link_libraries(occ_core_obj PUBLIC TBB::tbb)

if(NOT ENABLE_HOST_OPT)
    target_compile_definitions(occ_core_obj PUBLIC OCC_DISABLE_SIMD)
endif()

target_link_libraries(
    occ_core_obj
    PUBLIC
        Eigen3::Eigen
        fmt::fmt
        LBFGSpp::LBFGSpp
        scn::scn
        spdlog::spdlog
        Threads::Threads
        unordered_dense::unordered_dense
        _subprocess
)

set_source_files_properties(
    "${CMAKE_CURRENT_SOURCE_DIR}/molecular_axis.cpp"
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON
)

if("${USE_SYSTEM_BLAS}")
    target_link_libraries(occ_core PUBLIC ${BLAS_LIBRARIES})
    target_compile_definitions(occ_core PUBLIC EIGEN_USE_BLAS)
endif()

if("${USE_SYSTEM_LAPACK}")
    target_link_libraries(occ_core PUBLIC ${LAPACK_LIBRARIES})
    target_compile_definitions(occ_core PUBLIC OCC_HAVE_LAPACK)
endif()

if("${USE_OPENMP}")
    target_link_libraries(occ_core PUBLIC OpenMP::OpenMP_CXX)
endif()

target_link_libraries(occ_core PUBLIC TBB::tbb)

if(NOT ENABLE_HOST_OPT)
    target_compile_definitions(occ_core PUBLIC OCC_DISABLE_SIMD)
endif()

target_link_libraries(
    occ_core
    PUBLIC
        Eigen3::Eigen
        fmt::fmt
        LBFGSpp::LBFGSpp
        scn::scn
        spdlog::spdlog
        Threads::Threads
        unordered_dense::unordered_dense
        _subprocess
)
target_include_directories(occ_core PUBLIC ${OCC_INCLUDE_DIR})

target_compile_features(occ_core PUBLIC cxx_std_20)
