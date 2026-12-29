cmake_minimum_required(VERSION 3.24)
project(endor_qbat LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(ENDOR_ADDITIONAL_SOURCE_ROOTS "${CMAKE_CURRENT_SOURCE_DIR}/../../commons/faiss")
include(../../endor/endor_build.cmake)
# The shared Faiss build of src/commons/faiss, installed by experiments/build_endor.sh, and
# LightGBM's C library, which trains and runs the budget model.
find_package(OpenMP REQUIRED)
find_package(faiss CONFIG REQUIRED)
find_path(LIGHTGBM_INCLUDE_DIR LightGBM/c_api.h REQUIRED)
find_library(LIGHTGBM_LIBRARY _lightgbm REQUIRED)
endor_executable(endor_qbat_ivf_runner endor_qbat_ivf_runner.cpp)
target_include_directories(endor_qbat_ivf_runner PRIVATE ${LIGHTGBM_INCLUDE_DIR})
target_link_libraries(endor_qbat_ivf_runner PRIVATE faiss ${LIGHTGBM_LIBRARY} OpenMP::OpenMP_CXX)
