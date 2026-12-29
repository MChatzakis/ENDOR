#!/usr/bin/env bash
# Installs, without root, what Endor-DR-Bench needs besides a C++ compiler, into one folder
# (PREFIX, ~/endor-deps unless given), at the versions of the benchmark's first server:
#   - Python 3.12 (from Miniforge) with the packages of requirements.txt, CMake among them;
#   - OpenBLAS 0.3.24: BLAS and LAPACK for every Faiss copy, built without Fortran;
#   - GSL 2.8, for ConANN;
#   - LightGBM at commit 83c0ff3d, for ANNiE, LAET, DARTH+, PatienceEE-IVF and QBAT-IVF;
#   - Boost 1.74's headers, for the hnswlib copies of Ada-Ef and ANNiE.
# libtorch (Quake, LIRA and PCE-IVFPQ) is not installed here: experiments/build_endor.sh creates its
# environment the first time it builds them.
#
# It needs a C++ compiler with OpenMP (GCC 11 or later), make, perl, git, wget and tar.
#
# How to run (from any folder; it takes about half an hour):
#   bash experiments/install_dependencies.sh                # into ~/endor-deps
#   bash experiments/install_dependencies.sh /data/deps     # into another folder
# What to do next, it prints at the end (see also README "Setting up a server").
# A step whose result is already there is skipped, so a stopped run can simply be started again.
set -euo pipefail

# Every relative path below starts at the repository root.
cd "$(dirname "$0")/.."

PREFIX=$(realpath -m "${1:-$HOME/endor-deps}")
JOBS=${ENDOR_INSTALL_JOBS:-$(nproc)}
OPENBLAS_VERSION=0.3.24
GSL_VERSION=2.8
LIGHTGBM_COMMIT=83c0ff3de1925b0e2d4831a9ccb6ffc196aa795b
BOOST_VERSION=1.74.0
BOOST_FOLDER=boost_1_74_0
mkdir -p "$PREFIX/src" "$PREFIX/include"

# Python 3.12, from Miniforge, with the packages of requirements.txt (CMake among them).
if [[ ! -x "$PREFIX/python/bin/python" ]]; then
    echo "== Python"
    wget -O "$PREFIX/src/Miniforge3.sh" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash "$PREFIX/src/Miniforge3.sh" -b -u -p "$PREFIX/miniforge"
    # Through Miniforge's own Python: its bin/conda runs whichever python comes first on PATH.
    "$PREFIX/miniforge/bin/python" -m conda create -y -p "$PREFIX/python" python=3.12
fi
"$PREFIX/python/bin/python" -m pip install -r requirements.txt
# hephaestus, for query_generator.py, without its declared dependencies (requirements.txt says why).
"$PREFIX/python/bin/python" -m pip install --no-deps "hephaestus @ git+https://github.com/Cecca/hephaestus@e860de8b8ab7ad25b0d2862d1282a2b2d1ebd62d"
CMAKE="$PREFIX/python/bin/cmake"

# OpenBLAS, built for this CPU and without Fortran, which builds LAPACK from its C translation.
if [[ ! -f "$PREFIX/lib/libopenblas.so" ]]; then
    echo "== OpenBLAS $OPENBLAS_VERSION"
    wget -O "$PREFIX/src/OpenBLAS.tar.gz" "https://github.com/OpenMathLib/OpenBLAS/releases/download/v$OPENBLAS_VERSION/OpenBLAS-$OPENBLAS_VERSION.tar.gz"
    tar -xzf "$PREFIX/src/OpenBLAS.tar.gz" -C "$PREFIX/src"
    make -C "$PREFIX/src/OpenBLAS-$OPENBLAS_VERSION" -j "$JOBS" NOFORTRAN=1
    make -C "$PREFIX/src/OpenBLAS-$OPENBLAS_VERSION" install PREFIX="$PREFIX"
fi

# GSL.
if [[ ! -f "$PREFIX/lib/libgsl.so" ]]; then
    echo "== GSL $GSL_VERSION"
    wget -O "$PREFIX/src/gsl.tar.gz" "https://ftp.gnu.org/gnu/gsl/gsl-$GSL_VERSION.tar.gz"
    tar -xzf "$PREFIX/src/gsl.tar.gz" -C "$PREFIX/src"
    (cd "$PREFIX/src/gsl-$GSL_VERSION" && ./configure --prefix="$PREFIX" && make -j "$JOBS" && make install)
fi

# LightGBM's C library and headers, at the commit the benchmark's C++ trainers were checked with.
if [[ ! -f "$PREFIX/lib/lib_lightgbm.so" ]]; then
    echo "== LightGBM $LIGHTGBM_COMMIT"
    rm -rf "$PREFIX/src/LightGBM"
    git clone https://github.com/microsoft/LightGBM.git "$PREFIX/src/LightGBM"
    git -C "$PREFIX/src/LightGBM" checkout "$LIGHTGBM_COMMIT"
    git -C "$PREFIX/src/LightGBM" submodule update --init --recursive
    "$CMAKE" -S "$PREFIX/src/LightGBM" -B "$PREFIX/src/LightGBM/build" -DCMAKE_INSTALL_PREFIX="$PREFIX"
    "$CMAKE" --build "$PREFIX/src/LightGBM/build" -j "$JOBS"
    "$CMAKE" --install "$PREFIX/src/LightGBM/build"
fi

# Boost's headers: only header-only parts of Boost are used.
if [[ ! -f "$PREFIX/include/boost/version.hpp" ]]; then
    echo "== Boost $BOOST_VERSION headers"
    wget -O "$PREFIX/src/boost.tar.gz" "https://archives.boost.io/release/$BOOST_VERSION/source/$BOOST_FOLDER.tar.gz"
    tar -xzf "$PREFIX/src/boost.tar.gz" -C "$PREFIX/src" "$BOOST_FOLDER/boost"
    mv "$PREFIX/src/$BOOST_FOLDER/boost" "$PREFIX/include/boost"
fi

echo "== Installed into $PREFIX. Next:"
echo "1. Put its Python and CMake first on your PATH, for example in ~/.bashrc:"
echo "     export PATH=\"$PREFIX/python/bin:\$PATH\""
echo "2. In experiments/endor.conf, set DEPENDENCY_PREFIXES=\"$PREFIX\", and this server's DATA_DIR,"
echo "   BUILD_JOBS, INDEX_THREADS and SEARCH_THREADS."
echo "3. In scripts/dataset_organizer.py, set RAW_DIR, DATA_DIR and HF_DIR."
