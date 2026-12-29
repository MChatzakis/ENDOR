// ANNiE-quantile-faiss: ANNiE-quantile (a quantile regression of the distance budget, at
// ANNIE_QUANTILE) on the shared Faiss HNSW graph. All the work is in endor_annie_faiss_common.hpp.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf ANNiE-quantile-faiss
#include "endor_annie_faiss_common.hpp"
int main(int argc, char **argv) { return annie_faiss::run(argc, argv, annie_faiss::Loss::quantile); }
