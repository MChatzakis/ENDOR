// DARTH+ with lower bounds on the shared IVF index: a lower-quantile model decides
// when to stop once the regression model reaches the target.
// All the work is in endor_darth_common.hpp.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf DARTH+LB-IVF
#include "endor_darth_common.hpp"
int main(int argc, char **argv) { return darth::run(argc, argv, darth::Variant::plus_lower_bound, darth::IndexKind::ivf); }
