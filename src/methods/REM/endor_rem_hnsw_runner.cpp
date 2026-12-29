// Plain Faiss HNSW baseline: the shared REM runner tunes one efSearch per
// k/target on tuning queries, then applies it to every evaluation query. All the work
// is in endor_rem_common.hpp. It also builds the Faiss graph that DARTH+ on HNSW searches.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf REM-HNSW
#include "endor_rem_common.hpp"
int main(int argc, char **argv) { return rem::run(argc, argv, rem::Variant::hnsw); }
