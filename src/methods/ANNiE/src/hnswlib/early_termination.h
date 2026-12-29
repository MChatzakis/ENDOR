#pragma once

#include <LightGBM/boosting.h>
#include <LightGBM/c_api.h>

// TODOs for this file:
// 1. import lightGBM and create wrappers for model loading and prediction
// 2. create the input parameter structs for DARTH and LAET
// 3. implement any helper function that might be required.

namespace hnswlib
{
    // This wrapper is using the C_API of LightGBM to make sure that we use exactly the same version as the DARTH paper.
    class LGBMPredictor
    {
    private:
        BoosterHandle booster = nullptr;
        int out_iterations = 0;

    public:
        LGBMPredictor(const char *predictor_model_path)
        {
            if (LGBM_BoosterCreateFromModelfile(predictor_model_path, &out_iterations, &booster) != 0)
            {
                throw std::runtime_error("Error loading LightGBM model from file: " + std::string(predictor_model_path));
            }
        }

        ~LGBMPredictor()
        {
            LGBM_BoosterFree(booster);
        }

        double predictSingleRow(const double *data, int num_feats)
        {
            double out_result[1];
            long int out_len;

            int res = LGBM_BoosterPredictForMatSingleRow(
                this->booster,
                data,
                C_API_DTYPE_FLOAT64,
                num_feats,
                1,
                C_API_PREDICT_NORMAL,
                0,
                -1,
                "",
                &out_len,
                out_result);

            if (res != 0)
            {
                throw std::runtime_error("Error during LightGBM prediction");
            }

            if (out_len != 1)
            {
                throw std::runtime_error("Error: LightGBM prediction output length is not 1");
            }

            return out_result[0];
        }
    };

    typedef struct DARTHParameters
    {
        int ipi, mpi;
        int query_id;
        int k;
        int logging_frequency;
        double target_recall;
        bool inference_mode;
        int dimensions;                              // Number of dimensions in the dataset

        int result_ndc = 0;
        LGBMPredictor *recall_predictor;                 // todo make pointer
        std::unordered_set<unsigned int> *query_gt_node_ids; // Set containing ground truth ids for debugging
        FILE *log_file;                                  // File pointer for logging
        struct TrainingRow {
            int query_id;
            int nstep;
            int ndis;
            int ninserts;
            double firstNN;
            double closestNN;
            double furthestNN;
            double avgNN;
            double medianNN;
            double varNN;
            double perc25NN;
            double perc75NN;
            double gt_recall;
        };
        std::vector<TrainingRow> *output_rows = nullptr;
    } DARTHParameters;

    typedef struct LAETParameters
    {
        int k;
        int fam; // fixed amount of search in NDC
        float multiplier;
        int dimensions; // Number of dimensions in the dataset
        bool inference_mode; // when false, we will use the gt to generate LAET training data
        LGBMPredictor *ndc_predictor;
    } LAETParameters;

    typedef struct AnnieRefineParameters
    {
        int k;
        int dimensions;                    // query vector length
        int refine_step;                   // re-fire the refiner every refine_step new NDCs after the turning point
        int model1_prediction;             // initial NDC cap (model 1's per-query prediction)
        const double *static_feats;        // 22 ANNIE features captured at the turning point (caller-owned)
        int static_feat_dim;
        const float *query_vec;            // raw query vector, length = dimensions (caller-owned)
        LGBMPredictor *refine_predictor;   // shared booster; LGBM_SetMaxThreads(1) keeps OMP fan-out bounded
        int result_ndc = 0;
    } AnnieRefineParameters;

}
