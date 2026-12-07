add_library(occ_crystal_obj
    OBJECT
    "${CMAKE_CURRENT_SOURCE_DIR}/asymmetric_unit.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/crystal.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/crystal_relax.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/dimer_labeller.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/dimer_mapping_table.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/hkl.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/muldin.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/powder.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/site_mapping_table.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/spacegroup.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/standard_bonds.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/subgroup.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/subgroup_data.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/surface.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/symmetryoperation.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/unitcell.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/xray_form_factors.cpp"
    ${occ_INCLUDE_FILES}
)
add_library(occ_crystal $<TARGET_OBJECTS:occ_crystal_obj>)
target_include_directories(occ_crystal_obj PUBLIC ${OCC_INCLUDE_DIR})
target_link_libraries(occ_crystal_obj PUBLIC occ_core gemmi::gemmi)

target_link_libraries(occ_crystal PUBLIC occ_core gemmi::gemmi)
target_include_directories(occ_crystal PUBLIC ${OCC_INCLUDE_DIR})

target_compile_features(occ_crystal PUBLIC cxx_std_20)
