#pragma once
// Ada-Ef's distance model, distribution.bin, for both runners (endor_ada_ef_runner.cpp and
// ../Ada-Ef-faiss/endor_ada_ef_faiss_runner.cpp). Ada-Ef's own estimator (hnswlib/distribution.h,
// unchanged) takes the base as one Eigen matrix: a copy of all n x d floats, which was the whole
// extra memory of the step. MappedDistanceEstimator computes the same moments from the mapped base
// vectors, 64 rows at a time, without that copy.
//
// Each step is the one of distribution.h's compute_mean_parallel and compute_covariance_matrix2:
// the same threads, static schedule, per-thread sums, 64-row blocks and order of summation, and the
// same Eigen types. So distribution.bin is bit-identical to the one Ada-Ef's estimator writes.
#include <omp.h>
#include <algorithm>
#include <vector>
#include "hnswlib/distribution.h"

namespace ada_ef_endor
{
    // Ada-Ef's CosineDistanceEstimator, which models the distance 1-q.x with the base's mean and
    // full covariance. Despite its upstream name it performs no normalisation and is valid for raw
    // MIPS. hnswdis::save_estimator_to_file writes it as Ada-Ef's own estimator.
    class MappedDistanceEstimator : public hnswdis::CosineDistanceEstimator
    {
    public:
        // `base` gives row i's coordinates as base[i] (endor::MappedBase).
        template <class Base>
        explicit MappedDistanceEstimator(const Base &base)
        {
            const int n = base.count;
            const int d = base.dimension;
            const int num_threads = std::max(1, omp_get_max_threads());
            const int block_size = 64;

            // The mean, as compute_mean_parallel: each thread sums its static share of the rows,
            // then the sums are added in thread order.
            std::vector<hnswdis::RowVectorXf> local_sums(num_threads, hnswdis::RowVectorXf::Zero(d));
#pragma omp parallel
            {
                auto &local = local_sums[omp_get_thread_num()];
#pragma omp for schedule(static)
                for (int i = 0; i < n; ++i)
                    local += Eigen::Map<const hnswdis::RowVectorXf>(base[i], d);
            }
            means = hnswdis::RowVectorXf::Zero(d);
            for (const auto &sum : local_sums)
                means += sum;
            means /= float(n);

            // The covariance, as compute_covariance_matrix2: each thread adds the centred blocks of
            // its static share of the 64-row blocks into a d x d sum, then the sums are added in
            // thread order. A block is copied from the mapped rows, as Ada-Ef copies it from its
            // matrix.
            std::vector<hnswdis::MatrixXf> local_covs(num_threads, hnswdis::MatrixXf::Zero(d, d));
#pragma omp parallel
            {
                auto &local = local_covs[omp_get_thread_num()];
#pragma omp for schedule(static)
                for (int k = 0; k < n; k += block_size)
                {
                    int current_block = std::min(block_size, n - k);
                    hnswdis::MatrixXf block(current_block, d);
                    for (int row = 0; row < current_block; ++row)
                        block.row(row) = Eigen::Map<const hnswdis::RowVectorXf>(base[k + row], d);
                    block.rowwise() -= means;
                    local.noalias() += block.transpose() * block;
                }
            }
            covariance_matrix = hnswdis::MatrixXf::Zero(d, d);
            for (const auto &cov : local_covs)
                covariance_matrix += cov;
            covariance_matrix /= float(n - 1);
            variances = covariance_matrix.diagonal();
        }
    };
} // namespace ada_ef_endor
