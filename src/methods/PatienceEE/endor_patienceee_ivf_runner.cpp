// PatienceEE on the shared Faiss IVF: rule-only early exit by patience over probed lists, tuned
// per k and target on the tuning queries. All the work is in endor_patienceee.hpp.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf PatienceEE-IVF
#include "endor_patienceee.hpp"
int main(int argc, char **argv) { return pee::run(argc, argv); }
