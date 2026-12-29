# The index programs. The index builder (endor_build_index.cpp) builds every shared index, and
# endor_create_all_indexes.cpp has all the shared indexes of a dataset built at once. Both link the
# shared Faiss build of src/commons/faiss, installed by experiments/build_endor.sh.
cmake_minimum_required(VERSION 3.24)
project(endor_index_builder LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
include(../endor_build.cmake)
find_package(OpenMP REQUIRED)
find_package(faiss CONFIG REQUIRED)
# Both programs use PiP's copy of hnswlib: the builder to build the hnswlib graph, the other to
# load and check it.
endor_executable(endor_build_index endor_build_index.cpp)
target_include_directories(endor_build_index PRIVATE ../../methods/PiP)
target_link_libraries(endor_build_index PRIVATE faiss OpenMP::OpenMP_CXX)

# Builds every shared index of a dataset ahead of the runs (experiments/create_all_indexes.sh).
endor_executable(endor_create_all_indexes endor_create_all_indexes.cpp)
target_include_directories(endor_create_all_indexes PRIVATE ../../methods/PiP)
target_link_libraries(endor_create_all_indexes PRIVATE faiss OpenMP::OpenMP_CXX)
