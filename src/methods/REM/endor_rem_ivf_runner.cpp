// Plain Faiss IVF baseline: the shared REM runner tunes one nprobe per
// k/target on tuning queries, then applies it to every evaluation query. All the work
// is in endor_rem_common.hpp.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf REM-IVF
#include "endor_rem_common.hpp"
int main(int argc, char **argv) { return rem::run(argc, argv, rem::Variant::ivf); }
