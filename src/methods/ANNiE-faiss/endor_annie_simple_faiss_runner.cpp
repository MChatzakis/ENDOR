// ANNiE-simple-faiss: ANNiE-simple (an L1 regression of the distance budget) on the shared Faiss
// HNSW graph. All the work is in endor_annie_faiss_common.hpp, so that both variants use identical
// labels and features.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf ANNiE-simple-faiss
#include "endor_annie_faiss_common.hpp"
int main(int argc, char **argv) { return annie_faiss::run(argc, argv, annie_faiss::Loss::simple); }
