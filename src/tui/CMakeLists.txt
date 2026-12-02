add_library(occ_tui_obj
    OBJECT
    "${CMAKE_CURRENT_SOURCE_DIR}/canvas.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/scene.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/terminal.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/viewer.cpp"
    ${OCC_TUI_INCLUDE_FILES}
)
add_library(occ_tui $<TARGET_OBJECTS:occ_tui_obj>)
target_include_directories(occ_tui_obj PUBLIC ${OCC_INCLUDE_DIR})
target_link_libraries(occ_tui_obj PUBLIC occ_crystal occ_core)

target_link_libraries(occ_tui PUBLIC occ_crystal occ_core)
target_include_directories(occ_tui PUBLIC ${OCC_INCLUDE_DIR})
target_compile_features(occ_tui PUBLIC cxx_std_20)
