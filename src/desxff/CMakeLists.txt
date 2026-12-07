add_library(occ_desxff_obj
    OBJECT
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/frames.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ewald.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/evaluator.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/extxyz.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/derive.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/crystal.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/calculator.cpp"
)
add_library(occ_desxff $<TARGET_OBJECTS:occ_desxff_obj>)
target_include_directories(occ_desxff_obj PUBLIC ${OCC_INCLUDE_DIR})
target_link_libraries(occ_desxff_obj PUBLIC occ_core occ_crystal occ_mults occ_sht occ_qm occ_xdm nlohmann_json::nlohmann_json)
target_link_libraries(occ_desxff PUBLIC occ_core occ_crystal occ_mults occ_sht occ_qm occ_xdm nlohmann_json::nlohmann_json)
