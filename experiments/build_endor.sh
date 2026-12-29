#!/usr/bin/env bash
# Builds the Endor runners. Nothing is searched here.
#
# How to run (from any folder; a relative config path starts at the repository root):
#   bash experiments/build_endor.sh                               # every method in experiments/endor.conf
#   bash experiments/build_endor.sh experiments/endor.conf PiP    # only the methods named after the config
#   bash experiments/build_endor.sh my_run.conf                   # every method in another config
#   bash experiments/build_endor.sh --help
# experiments/run_endor.sh calls this script itself, so building first is optional.
#
# How it works: first the shared build of src/commons/faiss and the index builder
# ($BUILD_DIR/index_builder), which builds the shared indexes for every method. Then each method
# folder in src/methods/ is its own CMake project, built in $BUILD_DIR/<folder>. Quake, ConANN,
# DARTH and PatienceEE compile their own Faiss copies; REM, LAET, Auncel, LIRA, PCE-IVFPQ, QBAT and
# SPANN (SPANN-IVF) link the shared one, and so do PiP-faiss, Ada-Ef-faiss and ANNiE-faiss.
# Builds run one after another, never in the background, and any failure stops the script.
#
# ENDOR_SKIP_BUILD=1 compiles nothing: it only checks that the index builder and every selected
# runner are built already, and stops if one is missing or a method is unknown. It is for jobs
# that run at the same time from one finished build, as on a Slurm cluster (experiments/slurm/):
# CMake runs on one BUILD_DIR at the same time could corrupt it.
#
# To add a method: add a line to the table below and to the table in
# experiments/run_endor.sh, then add the method to METHODS in experiments/endor.conf.
# To build with more or fewer compiler workers, change BUILD_JOBS in the config.
set -euo pipefail

# Every relative path below starts at the repository root.
cd "$(dirname "$0")/.."

if [[ "${1:-}" == --help ]]; then
    echo "Usage: $0 [CONFIG_FILE] [METHOD ...]"
    echo "Defaults: experiments/endor.conf and its METHODS, built sequentially."
    exit 0
fi

# The config comes first; methods named after it replace the config's METHODS.
CONFIG=${1:-experiments/endor.conf}
if [[ $# -gt 0 ]]; then shift; fi
source "$CONFIG"
if [[ $# -gt 0 ]]; then METHODS="$*"; fi

# BUILD_JOBS must be a whole number above zero.
if [[ ! "$BUILD_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo 'BUILD_JOBS must be positive' >&2
    exit 2
fi

# Where the shared Faiss gets installed. CMake needs an absolute path here.
FAISS_PREFIX=$(realpath -m "$BUILD_DIR/faiss/install")
BUILT=" " # the method folders this command has built, each followed by a space
SKIP_BUILD=${ENDOR_SKIP_BUILD:-}

# The shared Faiss and the index builder (src/endor/index_builder), which every method needs: a
# runner has every missing shared index (IVF, Faiss HNSW, hnswlib HNSW) built by it, so an index
# is built the same way whichever method needs it first. Faiss's build options are in
# src/endor/endor_faiss_options.cmake.
if [[ "$SKIP_BUILD" == 1 ]]; then
    echo "Not building (ENDOR_SKIP_BUILD=1): checking the runners in $BUILD_DIR"
    if [[ ! -x "$BUILD_DIR/index_builder/endor_build_index" ]]; then
        echo "Not built: $BUILD_DIR/index_builder/endor_build_index (build without ENDOR_SKIP_BUILD first)" >&2
        exit 2
    fi
else
    echo "Configuring faiss"
    cmake -S src/commons/faiss -B "$BUILD_DIR/faiss" -C src/endor/endor_faiss_options.cmake -DCMAKE_PREFIX_PATH="$DEPENDENCY_PREFIXES"
    echo "Building faiss"
    cmake --build "$BUILD_DIR/faiss" --target faiss -j "$BUILD_JOBS"
    cmake --install "$BUILD_DIR/faiss" --prefix "$FAISS_PREFIX"
    echo "Configuring the index builder"
    cmake -S src/endor/index_builder -B "$BUILD_DIR/index_builder" -DCMAKE_PREFIX_PATH="$FAISS_PREFIX;$DEPENDENCY_PREFIXES"
    echo "Building the index builder"
    cmake --build "$BUILD_DIR/index_builder" --target endor_build_index -j "$BUILD_JOBS"
fi

for METHOD in $METHODS; do
    # The method table: SOURCE is the method's folder in src/methods/, and TARGETS
    # are the runners to build from it. All runners of a folder build together.
    case "$METHOD" in
        Quake) SOURCE=Quake; TARGETS=(endor_quake_runner) ;;
        ConANN) SOURCE=ConANN; TARGETS=(endor_conann_runner) ;;
        Ada-Ef) SOURCE=Ada-Ef; TARGETS=(endor_ada_ef_runner) ;;
        Ada-Ef-faiss) SOURCE=Ada-Ef-faiss; TARGETS=(endor_ada_ef_faiss_runner) ;;
        ANNiE-simple|ANNiE-quantile) SOURCE=ANNiE; TARGETS=(endor_annie_simple_runner endor_annie_quantile_runner) ;;
        ANNiE-simple-faiss|ANNiE-quantile-faiss)
            SOURCE=ANNiE-faiss
            TARGETS=(endor_annie_simple_faiss_runner endor_annie_quantile_faiss_runner) ;;
        REM-HNSW|REM-IVF) SOURCE=REM; TARGETS=(endor_rem_hnsw_runner endor_rem_ivf_runner) ;;
        PiP) SOURCE=PiP; TARGETS=(endor_pip_runner) ;;
        PiP-faiss) SOURCE=PiP-faiss; TARGETS=(endor_pip_faiss_runner) ;;
        LIRA) SOURCE=LIRA; TARGETS=(endor_lira_runner) ;;
        Auncel) SOURCE=Auncel; TARGETS=(endor_auncel_runner) ;;
        PCE-IVFPQ) SOURCE=PCE-IVFPQ; TARGETS=(endor_pce_ivfpq_runner) ;;
        QBAT-IVF) SOURCE=QBAT; TARGETS=(endor_qbat_ivf_runner) ;;
        LAET-IVF|LAET-HNSW) SOURCE=LAET; TARGETS=(endor_laet_ivf_runner endor_laet_hnsw_runner) ;;
        DARTH+-HNSW|DARTH+-IVF|DARTH+LB-HNSW|DARTH+LB-IVF)
            SOURCE=DARTH
            TARGETS=(endor_darth_plus_hnsw_runner endor_darth_plus_ivf_runner
                     endor_darth_plus_lb_hnsw_runner endor_darth_plus_lb_ivf_runner) ;;
        PatienceEE-IVF) SOURCE=PatienceEE; TARGETS=(endor_patienceee_ivf_runner) ;;
        SPANN-IVF) SOURCE=SPANN; TARGETS=(endor_spann_ivf_runner) ;;
        *) echo "No Endor runner for method: $METHOD" >&2; exit 2 ;;
    esac

    # Methods of one folder, such as the two REM variants, need only one build.
    if [[ "$BUILT" == *" $SOURCE "* ]]; then continue; fi

    # Without building, the folder's runners must be there already.
    if [[ "$SKIP_BUILD" == 1 ]]; then
        for TARGET in "${TARGETS[@]}"; do
            if [[ ! -x "$BUILD_DIR/$SOURCE/$TARGET" ]]; then
                echo "Not built: $BUILD_DIR/$SOURCE/$TARGET (build without ENDOR_SKIP_BUILD first)" >&2
                exit 2
            fi
        done
        BUILT+="$SOURCE "
        continue
    fi

    # Where CMake looks for dependencies, and extra CMake options; both grow below.
    PREFIXES=$DEPENDENCY_PREFIXES
    CMAKE_ARGS=()

    # The methods that link the shared Faiss find it here.
    if [[ "$SOURCE" == REM || "$SOURCE" == LAET || "$SOURCE" == Auncel || "$SOURCE" == LIRA ||
          "$SOURCE" == PCE-IVFPQ || "$SOURCE" == QBAT || "$SOURCE" == SPANN || "$SOURCE" == PiP-faiss ||
          "$SOURCE" == Ada-Ef-faiss || "$SOURCE" == ANNiE-faiss ]]; then
        PREFIXES="$FAISS_PREFIX;$PREFIXES"
    fi

    # Ada-Ef (and Ada-Ef-faiss) uses the Eigen headers that ship with ANNiE.
    if [[ "$SOURCE" == Ada-Ef || "$SOURCE" == Ada-Ef-faiss ]]; then
        CMAKE_ARGS+=(-DEIGEN_INCLUDE_DIR="$PWD/src/methods/ANNiE/src")
    fi

    # Quake, LIRA and PCE-IVFPQ link libtorch, from CPU-only PyTorch in its own Python
    # environment, created here if missing. Set TORCH_ENV_DIRECTORY in the config to use another.
    if [[ "$SOURCE" == Quake || "$SOURCE" == LIRA || "$SOURCE" == PCE-IVFPQ ]]; then
        TORCH_ENV_DIRECTORY=${TORCH_ENV_DIRECTORY:-$BUILD_DIR/venvs/torch}
        TORCH_PYTHON="$TORCH_ENV_DIRECTORY/bin/python"
        if [[ ! -x "$TORCH_PYTHON" ]]; then python3 -m venv "$TORCH_ENV_DIRECTORY"; fi
        # Install the pinned packages unless a CPU-only torch is already there.
        if ! "$TORCH_PYTHON" -c 'import torch; assert torch.version.cuda is None' >/dev/null 2>&1; then
            "$TORCH_PYTHON" -m pip install -r src/endor/torch-requirements-cpu.txt
        fi
        # Tell CMake where that torch is.
        TORCH_PREFIX=$("$TORCH_PYTHON" -c 'import torch; print(torch.utils.cmake_prefix_path)')
        PREFIXES="$TORCH_PREFIX;$PREFIXES"
    fi

    echo "Configuring $SOURCE"
    cmake -S "src/methods/$SOURCE" -B "$BUILD_DIR/$SOURCE" -DCMAKE_PREFIX_PATH="$PREFIXES" "${CMAKE_ARGS[@]}"
    echo "Building $SOURCE"
    cmake --build "$BUILD_DIR/$SOURCE" --target "${TARGETS[@]}" -j "$BUILD_JOBS"
    BUILT+="$SOURCE "
done
