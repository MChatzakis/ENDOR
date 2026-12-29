# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.23.1 FATAL_ERROR)

project(faiss
  VERSION 1.7.4
  DESCRIPTION "A library for efficient similarity search and clustering of dense vectors."
  HOMEPAGE_URL "https://github.com/facebookresearch/faiss"
  LANGUAGES CXX)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 14)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

# Endor: PatienceEE's runner (end of this file) and the fork it searches with. The
# fork gets the same compile flags as every runner, set before endor_build.cmake records them
# in the source fingerprint (as in src/methods/DARTH/CMakeLists.txt), without Python, the C API
# or upstream's tests.
set(CMAKE_CXX_FLAGS "-O3 -march=native" CACHE STRING "" FORCE)
set(FAISS_OPT_LEVEL generic CACHE STRING "" FORCE)
set(FAISS_ENABLE_PYTHON OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_C_API OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
include(../../endor/endor_build.cmake)
# The fork's IndexIVF.h includes LightGBM's C++ headers, so it and every program including it
# need them; the fork's own CMake reads these two variables.
find_path(LIGHTGBM_INCLUDE LightGBM/boosting.h REQUIRED)
find_library(LIGHTGBM_LIBRARIES _lightgbm REQUIRED)
# As LightGBM's own x86 build defines it: its headers then take _mm_malloc from <mm_malloc.h>
# rather than redefining it, which clashes with the intrinsics headers faiss includes.
add_compile_definitions(MM_MALLOC=1)

# Valid values are "generic", "avx2".
option(FAISS_OPT_LEVEL "" "generic")
option(FAISS_ENABLE_PYTHON "Build Python extension." ON)
option(FAISS_ENABLE_C_API "Build C API." OFF)

add_subdirectory(faiss)

if(FAISS_ENABLE_PYTHON)
  add_subdirectory(faiss/python)
endif()

if(FAISS_ENABLE_C_API)
  add_subdirectory(c_api)
endif()

# CTest must be included in the top level to enable `make test` target.
include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)

endif()

# Endor: the PatienceEE runner (rule-only patience on the shared Faiss IVF). OpenMP, as for every
# runner: evaluate() and tune_grid search SEARCH_THREADS queries at a time, each on one thread.
find_package(OpenMP REQUIRED)
endor_executable(endor_patienceee_ivf_runner endor_patienceee_ivf_runner.cpp)
set_target_properties(endor_patienceee_ivf_runner PROPERTIES CXX_STANDARD 20)
# As a system include directory: it is searched after the fork's own, so a prefix that also
# holds a faiss installation (a conda environment with faiss-cpu) cannot shadow the fork's
# headers.
target_include_directories(endor_patienceee_ivf_runner SYSTEM PRIVATE ${LIGHTGBM_INCLUDE})
target_link_libraries(endor_patienceee_ivf_runner PRIVATE faiss OpenMP::OpenMP_CXX)
