add_library(occ_qm_obj
    OBJECT
    "${CMAKE_CURRENT_SOURCE_DIR}/auto_aux_basis.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/cdiis.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/convergence_accelerator.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/coulomb_metric.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/df_packed_store.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/chelpg.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/cint_interface.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ediis.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/adiis.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fitting_basis.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/gradients.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/guess_density.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/initial_guess.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/hf.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/cphf.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/integral_backend.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/integral_engine_2c.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/integral_engine_3c.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/integral_engine_4c.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/integral_engine_esp.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/integral_engine_grad1.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/integral_engine_grad2.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/integral_engine_hess.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/integral_engine_point_charges.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/integral_engine_response.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/seminumerical_exchange_grad.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/seminumerical_exchange_hess.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/integral_engine_df.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/integral_engine_df_grad.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/integral_engine_df_khess.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/localization.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/merge.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mo.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/oniom.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/orbital_smearing.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/orthogonalizer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/partitioning.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/scf.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/scf_method.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/seminumerical_exchange.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/split_ri_j.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/split_ri_j_kernels.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/wavefunction.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/io/conversion.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/io/fchkreader.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/io/fchkwriter.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/io/gaussian_input_file.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/io/moldenreader.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/io/moldenwriter.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/io/orca_json.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/io/qcschema.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/io/wavefunction_json.cpp"
    ${OCC_QM_INCLUDE_FILES}
)
add_library(occ_qm $<TARGET_OBJECTS:occ_qm_obj>)
target_include_directories(occ_qm_obj PUBLIC ${OCC_INCLUDE_DIR} ${GEMMI_INCLUDE_DIR})
target_link_libraries(
    occ_qm_obj
    PUBLIC
        occ_core
        occ_gto
        occ_ints
        occ_numint
        occ_disp
        occ_io
        nlohmann_json::nlohmann_json
        libcint::libcint
)

target_link_libraries(
    occ_qm
    PUBLIC
        occ_core
        occ_gto
        occ_ints
        occ_numint
        occ_disp
        occ_io
        nlohmann_json::nlohmann_json
        libcint::libcint
)
target_include_directories(
    occ_qm
    PUBLIC ${OCC_INCLUDE_DIR} ${GEMMI_INCLUDE_DIR}
)

target_compile_features(occ_qm PUBLIC cxx_std_20)

if(OCC_USE_EMINT)
    target_sources(occ_qm_obj PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/emint_backend.cpp")
    target_compile_definitions(occ_qm_obj PRIVATE OCC_HAVE_EMINT)
    target_link_libraries(occ_qm_obj PRIVATE emint::ffi)
    target_link_libraries(occ_qm PUBLIC emint::ffi)
endif()

# The split RI-J kernels pass vector types between always-inlined helpers, so
# GCC's note that their ABI differs between targets does not apply.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/split_ri_j_kernels.cpp"
        PROPERTIES COMPILE_OPTIONS "-Wno-psabi"
                   SKIP_UNITY_BUILD_INCLUSION ON
    )
endif()
