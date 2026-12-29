// DARTH+ with lower bounds on the shared Faiss HNSW graph: a lower-quantile model
// decides when to stop once the regression model reaches the target.
// All the work is in endor_darth_common.hpp. It searches the graph that REM-HNSW builds, so run
// REM-HNSW first.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf DARTH+LB-HNSW
#include "endor_darth_common.hpp"
int main(int argc, char **argv) { return darth::run(argc, argv, darth::Variant::plus_lower_bound, darth::IndexKind::hnsw); }
