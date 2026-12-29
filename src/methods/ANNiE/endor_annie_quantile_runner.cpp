// ANNiE-quantile: the distance budget comes from a quantile-regression model. The level
// is ANNIE_QUANTILE (METHOD_SETTINGS in experiments/endor.conf), and this model is trained separately
// from the L1 model. All the work is in endor_annie_common.hpp.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf ANNiE-quantile
#include "endor_annie_common.hpp"
int main(int argc, char **argv) { return annie_endor::run(argc, argv, annie_endor::Loss::quantile); }
