// LAET-HNSW uses its unbounded layer-zero candidate queue and learned distance
// budget on the shared Faiss graph; each search runs on one thread.
// All the work is in endor_laet_common.hpp.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf LAET-HNSW
#include "endor_laet_common.hpp"
int main(int argc, char **argv) { return laet::run<laet::hnsw>(argc, argv); }
