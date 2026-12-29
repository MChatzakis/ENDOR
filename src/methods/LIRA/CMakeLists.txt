cmake_minimum_required(VERSION 3.24)
project(endor_lira LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(ENDOR_ADDITIONAL_SOURCE_ROOTS "${CMAKE_CURRENT_SOURCE_DIR}/../../commons/faiss")
include(../../endor/endor_build.cmake)
# The shared Faiss build of src/commons/faiss, installed by experiments/build_endor.sh, and
# libtorch, CPU-only PyTorch's C++ library, which trains the probing model (endor_lira_train.hpp).
find_package(OpenMP REQUIRED)
find_package(faiss CONFIG REQUIRED)
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
# libtorch is linked before Faiss, so that it loads first and its matrix products use its own
# BLAS (MKL), as in PyTorch, not the OpenBLAS that Faiss brings. Faiss's k-means then runs on MKL.
endor_executable(endor_lira_runner endor_lira_runner.cpp)
target_link_libraries(endor_lira_runner PRIVATE ${TORCH_LIBRARIES} faiss OpenMP::OpenMP_CXX)
