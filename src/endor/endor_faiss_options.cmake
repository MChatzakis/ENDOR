# Build options for src/commons/faiss, the one Faiss build that REM, LAET, Auncel
# and LIRA link. experiments/build_endor.sh passes this file with `cmake -C` and
# installs the library under $BUILD_DIR/faiss/install.
set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS "-O3 -march=native" CACHE STRING "" FORCE)
set(CMAKE_INSTALL_MESSAGE LAZY CACHE STRING "" FORCE)
set(FAISS_OPT_LEVEL generic CACHE STRING "" FORCE)
set(FAISS_ENABLE_MKL OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_C_API OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_EXTRAS OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_SVS OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
