# Use the same optimized/assertion policy for every benchmark runner/library.
set(CMAKE_BUILD_TYPE Release CACHE STRING "Benchmark build type" FORCE)

# Fingerprint the algorithm, runner, shared code and build rules.
# Both ANNiE executables deliberately receive the same source identity.
file(GLOB_RECURSE ENDOR_SOURCE_FILES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/*.h" "${CMAKE_CURRENT_SOURCE_DIR}/*.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt" "${CMAKE_CURRENT_SOURCE_DIR}/*.cmake")
file(GLOB ENDOR_COMMON_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../../endor/*.hpp" "${CMAKE_CURRENT_SOURCE_DIR}/../../endor/*.cmake")
foreach(root IN LISTS ENDOR_ADDITIONAL_SOURCE_ROOTS)
  file(GLOB_RECURSE extra_sources CONFIGURE_DEPENDS "${root}/*.h" "${root}/*.hpp" "${root}/*.cpp" "${root}/*.cmake" "${root}/CMakeLists.txt")
  list(APPEND ENDOR_SOURCE_FILES ${extra_sources})
endforeach()
list(APPEND ENDOR_SOURCE_FILES ${ENDOR_COMMON_FILES})
list(APPEND ENDOR_SOURCE_FILES "${CMAKE_CURRENT_LIST_FILE}")
list(SORT ENDOR_SOURCE_FILES)
set(ENDOR_SOURCE_DIGEST "${CMAKE_CXX_COMPILER_ID}|${CMAKE_CXX_COMPILER_VERSION}|${CMAKE_CXX_STANDARD}|${CMAKE_BUILD_TYPE}|${CMAKE_CXX_FLAGS}|${CMAKE_CXX_FLAGS_RELEASE}|-O3 -march=native")
# Paths are hashed relative to src/, so a copy of the repository elsewhere (such
# as a benchmark run's snapshot) has the same source identity in result metadata.
get_filename_component(ENDOR_SRC_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
foreach(source IN LISTS ENDOR_SOURCE_FILES)
  get_filename_component(source "${source}" ABSOLUTE)
  file(RELATIVE_PATH relative "${ENDOR_SRC_ROOT}" "${source}")
  if(NOT "/${relative}" MATCHES "/(build[^/]*|work|[.]venv|[.]git)/")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
    file(SHA256 "${source}" digest)
    string(APPEND ENDOR_SOURCE_DIGEST "${relative}:${digest}\n")
  endif()
endforeach()
string(SHA256 ENDOR_SOURCE_ID "${ENDOR_SOURCE_DIGEST}")

# The index builder (src/endor/index_builder), which builds every shared index. Runners call
# it from the folder experiments/build_endor.sh builds it in, next to their own build folder.
get_filename_component(ENDOR_INDEX_BUILDER "${CMAKE_BINARY_DIR}/../index_builder/endor_build_index" ABSOLUTE)

# Every runner and check: optimized for this CPU, tagged with the source identity, and told
# where the index builder is.
function(endor_executable name source)
  add_executable(${name} ${source})
  target_compile_options(${name} PRIVATE -O3 -march=native)
  target_compile_definitions(${name} PRIVATE ENDOR_SOURCE_ID="${ENDOR_SOURCE_ID}"
                                             ENDOR_INDEX_BUILDER="${ENDOR_INDEX_BUILDER}")
endfunction()
