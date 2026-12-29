// ANNiE-simple: the distance budget comes from an L1 regression model, which predicts the
// median budget. All the work is in endor_annie_common.hpp, so that both variants use
// identical graphs, labels and features.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf ANNiE-simple
#include "endor_annie_common.hpp"
int main(int argc, char **argv) { return annie_endor::run(argc, argv, annie_endor::Loss::simple); }
