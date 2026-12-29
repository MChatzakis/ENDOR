// DARTH+ on the shared IVF index: adaptive trace logging and query features.
// All the work is in endor_darth_common.hpp.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf DARTH+-IVF
#include "endor_darth_common.hpp"
int main(int argc, char **argv) { return darth::run(argc, argv, darth::Variant::plus, darth::IndexKind::ivf); }
