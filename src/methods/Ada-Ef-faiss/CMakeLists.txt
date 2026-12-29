cmake_minimum_required(VERSION 3.24)
project(endor_ada_ef_faiss LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
# The shared Faiss, and Ada-Ef's own code (its distance model, table format and Sketch).
set(ENDOR_ADDITIONAL_SOURCE_ROOTS "${CMAKE_CURRENT_SOURCE_DIR}/../../commons/faiss" "${CMAKE_CURRENT_SOURCE_DIR}/../Ada-Ef")
include(../../endor/endor_build.cmake)
# The shared Faiss build of src/commons/faiss, installed by experiments/build_endor.sh.
find_package(OpenMP REQUIRED)
find_package(faiss CONFIG REQUIRED)
find_path(EIGEN_INCLUDE_DIR Eigen/Dense HINTS ../ANNiE/src PATH_SUFFIXES eigen3 REQUIRED)
# Boost's headers, which ANNiE's hnswlib includes (header-only parts): the system's, or those in a
# DEPENDENCY_PREFIXES folder (experiments/install_dependencies.sh installs them there).
find_path(BOOST_INCLUDE_DIR boost/version.hpp REQUIRED)
endor_executable(endor_ada_ef_faiss_runner endor_ada_ef_faiss_runner.cpp)
target_include_directories(endor_ada_ef_faiss_runner PRIVATE ${EIGEN_INCLUDE_DIR} ${BOOST_INCLUDE_DIR})
target_link_libraries(endor_ada_ef_faiss_runner PRIVATE faiss OpenMP::OpenMP_CXX)
