// Fit LAET's IVF stopping predictor, tune its multiplier per recall
// target, and evaluate the frozen choices through the common Endor protocol.
// All the work is in endor_laet_common.hpp.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf LAET-IVF
#include "endor_laet_common.hpp"
int main(int argc, char **argv) { return laet::run<laet::ivf>(argc, argv); }
