// DARTH+ on the shared Faiss HNSW graph: adaptive trace logging and query features.
// All the work is in endor_darth_common.hpp. It searches the graph that REM-HNSW builds, so run
// REM-HNSW first.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf DARTH+-HNSW
#include "endor_darth_common.hpp"
int main(int argc, char **argv) { return darth::run(argc, argv, darth::Variant::plus, darth::IndexKind::hnsw); }
