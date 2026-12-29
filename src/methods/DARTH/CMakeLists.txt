# DARTH+'s Endor runners and the DARTH fork of FAISS they search with.
cmake_minimum_required(VERSION 3.24.0 FATAL_ERROR)

project(faiss
  VERSION 1.8.0
  DESCRIPTION "A library for efficient similarity search and clustering of dense vectors."
  HOMEPAGE_URL "https://github.com/facebookresearch/faiss"
  LANGUAGES CXX)
include(GNUInstallDirs)

# FAISS builds as C++17; the runners use C++20 like every Endor runner.
set(CMAKE_CXX_STANDARD 17)
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
# The same compile flags as the shared Faiss build (src/endor/endor_faiss_options.cmake),
# set before endor_build.cmake records them in the source fingerprint.
set(CMAKE_CXX_FLAGS "-O3 -march=native" CACHE STRING "" FORCE)
set(FAISS_OPT_LEVEL generic CACHE STRING "" FORCE)
include(../../endor/endor_build.cmake)

# DARTH+'s recall predictors and the runners' trainer use LightGBM's C API.
find_path(LIGHTGBM_INCLUDE_DIR LightGBM/c_api.h REQUIRED)
find_library(LIGHTGBM_LIBRARY _lightgbm REQUIRED)
find_package(OpenMP REQUIRED)
add_subdirectory(faiss)

foreach(runner darth_plus_hnsw darth_plus_ivf darth_plus_lb_hnsw darth_plus_lb_ivf)
  endor_executable(endor_${runner}_runner endor_${runner}_runner.cpp)
  set_target_properties(endor_${runner}_runner PROPERTIES CXX_STANDARD 20)
  target_link_libraries(endor_${runner}_runner PRIVATE faiss OpenMP::OpenMP_CXX)
endforeach()
