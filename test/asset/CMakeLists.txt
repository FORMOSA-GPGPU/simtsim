# Copy test files to build dir, also track changes
set(TEST_FILES "raymarch.png" "raytrace.png" "blur_640x480.jpg")

set(DEST_TEST_FILES "")

foreach(SRC_FILE ${TEST_FILES})
  set(SRC_PATH "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_FILE}")
  set(DEST_PATH "${CMAKE_CURRENT_BINARY_DIR}/${SRC_FILE}")

  get_filename_component(DEST_DIR "${DEST_PATH}" DIRECTORY)

  add_custom_command(
    OUTPUT "${DEST_PATH}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${DEST_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${SRC_PATH}" "${DEST_PATH}"
    DEPENDS "${SRC_PATH}"
    COMMENT "Copying asset: ${SRC_FILE}"
  )

  list(APPEND DEST_TEST_FILES "${DEST_PATH}")
endforeach()

add_custom_target(copy_assets DEPENDS ${DEST_TEST_FILES})
