// SPANN-IVF on the shared Faiss IVF: SPANN's query-aware pruning chooses each query's lists,
// with epsilon tuned per k and target on the tuning queries. All the work is in
// endor_spann_ivf.hpp.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf SPANN-IVF
#include "endor_spann_ivf.hpp"
int main(int argc, char **argv) { return spann_ivf::run(argc, argv); }
