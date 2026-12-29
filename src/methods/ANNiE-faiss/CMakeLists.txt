cmake_minimum_required(VERSION 3.24)
project(endor_annie_faiss LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
# The shared Faiss, and ANNiE's own code (its port, hnswlib's helpers and its trainer).
set(ENDOR_ADDITIONAL_SOURCE_ROOTS "${CMAKE_CURRENT_SOURCE_DIR}/../../commons/faiss" "${CMAKE_CURRENT_SOURCE_DIR}/../ANNiE")
include(../../endor/endor_build.cmake)
# The shared Faiss build of src/commons/faiss, installed by experiments/build_endor.sh.
find_package(OpenMP REQUIRED)
find_package(faiss CONFIG REQUIRED)
find_path(LIGHTGBM_INCLUDE_DIR LightGBM/c_api.h REQUIRED)
find_library(LIGHTGBM_LIBRARY _lightgbm REQUIRED)
# Boost's headers, which ANNiE's hnswlib includes (header-only parts): the system's, or those in a
# DEPENDENCY_PREFIXES folder (experiments/install_dependencies.sh installs them there).
find_path(BOOST_INCLUDE_DIR boost/version.hpp REQUIRED)
foreach(variant simple quantile)
  endor_executable(endor_annie_${variant}_faiss_runner endor_annie_${variant}_faiss_runner.cpp)
  target_include_directories(endor_annie_${variant}_faiss_runner PRIVATE ../ANNiE/src ${LIGHTGBM_INCLUDE_DIR} ${BOOST_INCLUDE_DIR})
  target_link_libraries(endor_annie_${variant}_faiss_runner PRIVATE faiss OpenMP::OpenMP_CXX ${LIGHTGBM_LIBRARY})
endforeach()
