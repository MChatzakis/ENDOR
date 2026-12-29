#pragma once

#include <LightGBM/c_api.h>
#include <faiss/Index.h>
#include <faiss/impl/platform_macros.h>
#include <sys/time.h>

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace faiss {

// Appends printf-style text. Queries run in parallel, so each query's log rows
// are built in its own string and written in query order when the log closes.
inline void append_format(std::string& out, const char* format, ...) {
  va_list args, size_args;
  va_start(args, format);
  va_copy(size_args, args);
  int size = vsnprintf(nullptr, 0, format, size_args);
  va_end(size_args);
  size_t start = out.size();
  out.resize(start + size + 1);
  vsnprintf(&out[start], size + 1, format, args);
  out.resize(start + size);
  va_end(args);
}

// Writes the buffered per-query rows in query order and closes the log.
inline void write_rows_and_close(FILE*& log_file, std::vector<std::string>& rows) {
  if (!log_file) {
    return;
  }
  for (const auto& row : rows) {
    fputs(row.c_str(), log_file);
  }
  rows.clear();
  fclose(log_file);
  log_file = nullptr;
}

typedef BoosterHandle LGBMModel;

// Loads a LightGBM model for single-row predictions from parallel search threads.
// LightGBM keeps one prediction buffer per OpenMP thread, sized by its thread limit
// when the single-row predictor is first used. So the limit covers every search
// thread, and that first use happens here, before any parallel search starts.
inline BoosterHandle load_booster(const char* model_path) {
  BoosterHandle booster = nullptr;
  int iterations = 0;
  if (LGBM_BoosterCreateFromModelfile(model_path, &iterations, &booster) != 0) {
    throw std::runtime_error(std::string("Error loading LightGBM model from ") + model_path);
  }
  LGBM_SetMaxThreads(omp_get_max_threads());
  int features = 0;
  LGBM_BoosterGetNumFeature(booster, &features);
  std::vector<double> zeros(features, 0.0);
  double prediction = 0;
  int64_t length = 0;
  if (LGBM_BoosterPredictForMatSingleRow(booster, zeros.data(), C_API_DTYPE_FLOAT64, features, 1,
                                         C_API_PREDICT_NORMAL, 0, -1, "", &length, &prediction) != 0) {
    throw std::runtime_error(std::string("Error predicting with LightGBM model ") + model_path);
  }
  return booster;
}

typedef struct LGBMPredictor {
  LGBMModel model;

  LGBMPredictor() : model(nullptr) {}

  LGBMPredictor(char* model_path) : model(load_booster(model_path)) {}

  ~LGBMPredictor() {
    if (model) {
      LGBM_BoosterFree(model);
    }
  }

  double predict(const double* features, int num_features) {
    double out_result[1];
    long int out_len;

    int res = LGBM_BoosterPredictForMatSingleRow(
        model,
        features,
        C_API_DTYPE_FLOAT64,
        num_features,
        1,
        C_API_PREDICT_NORMAL,
        0,
        -1,
        "",
        &out_len,
        out_result);

    if (res != 0) {
      throw std::runtime_error("Error during LightGBM prediction");
    }

    return out_result[0];
  }

} LGBMPredictor;

typedef struct DeclarativeRecallDataManager {
  idx_t nq, k, d;

  const float* queries = nullptr;

  char* log_filename = nullptr;

  // The current results of every query (k per query), and the true neighbors
  // that define a trace's recall labels.
  float* distances = nullptr;
  idx_t* labels = nullptr;
  idx_t* gt = nullptr;

  // for darth-plus: calculate query stats
  bool use_query_dim_features = false;
  char query_dim_features_names[8][25] = {"q_dim_avg", "q_dim_std", "q_dim_min", "q_dim_max", "q_dim_median", "q_dim_l1", "q_dim_l2", "q_dim_range"};
  int total_query_dim_features = 8;                       // features: mean, std, min, max, median, l1, l2, range
  std::vector<std::vector<float>> query_dim_features;     // pre-computed query dimension features, one row per query

  DeclarativeRecallDataManager();

  DeclarativeRecallDataManager(
      float* distances,
      idx_t* labels,
      idx_t* gt,
      idx_t nq,
      idx_t d,
      idx_t k,
      const float* queries,
      char* log_filename);

  double elapsed_secs();

  float get_avg_dist_of_query(idx_t q_id);

  float get_nearest_dist_of_query(idx_t q_id);

  float get_furthest_dist_of_query(idx_t q_id);

  float get_recallk(idx_t query_idx);

  float get_variance_of_query(idx_t q_id);

  float get_percentile_of_query(idx_t q_id, float percentile);

  // DARTH+ features of the query vector itself. Callers that time searches
  // compute them inside the timed search.
  void precompute_query_dimension_features() {
    use_query_dim_features = true;
    query_dim_features.assign(nq, std::vector<float>(total_query_dim_features));

    for (idx_t i = 0; i < nq; i++) {
      // compute features denoted in query_dim_features_names:
      const float* query = queries + i * d;

      // Calculate average
      float sum = 0;
      for (idx_t j = 0; j < d; j++) {
        sum += query[j];
      }
      query_dim_features[i][0] = sum / d;  // avg

      // Calculate std dev
      float variance = 0;
      for (idx_t j = 0; j < d; j++) {
        variance += (query[j] - query_dim_features[i][0]) * (query[j] - query_dim_features[i][0]);
      }
      query_dim_features[i][1] = std::sqrt(variance / d);  // std

      // Calculate min/max
      float min_val = query[0];
      float max_val = query[0];
      for (idx_t j = 1; j < d; j++) {
        if (query[j] < min_val) min_val = query[j];
        if (query[j] > max_val) max_val = query[j];
      }
      query_dim_features[i][2] = min_val;  // min
      query_dim_features[i][3] = max_val;  // max

      // Calculate median (approximate using mean of middle values)
      std::vector<float> sorted_dims(query, query + d);
      std::sort(sorted_dims.begin(), sorted_dims.end());
      query_dim_features[i][4] = d % 2 == 0 ? (sorted_dims[d / 2 - 1] + sorted_dims[d / 2]) / 2.0f : sorted_dims[d / 2];  // median

      // Calculate L1 norm
      float l1_norm = 0;
      for (idx_t j = 0; j < d; j++) {
        l1_norm += std::abs(query[j]);
      }
      query_dim_features[i][5] = l1_norm;  // l1

      // Calculate L2 norm
      float l2_norm = 0;
      for (idx_t j = 0; j < d; j++) {
        l2_norm += query[j] * query[j];
      }
      query_dim_features[i][6] = std::sqrt(l2_norm);  // l2

      // Calculate range
      query_dim_features[i][7] = max_val - min_val;  // range
    }
  }

} DeclarativeRecallDataManager;

// The model features, in the order the predictors below pass them to LightGBM.
// Trainers read these columns, by name, from the training traces.
// DARTH+ on HNSW: features of the search state, then of the query itself.
inline const std::vector<std::string> darth_plus_hnsw_features = {
    "step", "dists", "inserts", "first_nn_dist", "nn_dist", "avg_dist",
    "furthest_dist", "variance", "percentile_50", "percentile_25", "percentile_75",
    "q_dim_avg", "q_dim_std", "q_dim_min", "q_dim_max", "q_dim_median", "q_dim_l1", "q_dim_l2", "q_dim_range"};
// DARTH+ on IVF also uses the distance to the centroid of the list being scanned.
inline const std::vector<std::string> darth_plus_ivf_features = {
    "step", "dists", "inserts", "first_nn_dist", "curr_centroid_dist", "nn_dist", "avg_dist",
    "furthest_dist", "variance", "percentile_50", "percentile_25", "percentile_75",
    "q_dim_avg", "q_dim_std", "q_dim_min", "q_dim_max", "q_dim_median", "q_dim_l1", "q_dim_l2", "q_dim_range"};

typedef struct AdaptiveLogInterval {
  double min_recall;
  double max_recall;
  int interval;
} AdaptiveLogInterval;

inline float centroid_distance_at_step(
    const std::vector<float>& centroid_distances,
    int nstep) {
  if (centroid_distances.empty()) {
    throw std::runtime_error("Centroid distances are empty");
  }
  const size_t centroid_index = std::min(
      static_cast<size_t>(std::max(nstep, 0)),
      centroid_distances.size() - 1);
  return centroid_distances[centroid_index];
}

typedef struct DeclarativeRecallDataCollectorHNSW {
  DeclarativeRecallDataManager* data_manager = nullptr;
  FILE* log_file = nullptr;

  const std::vector<AdaptiveLogInterval> adaptive_logging_intervals;
  double high_recall_cutoff_percentage = 30.0;  // extra search after recall first reaches 1.0

  DeclarativeRecallDataCollectorHNSW();

  DeclarativeRecallDataCollectorHNSW(
      DeclarativeRecallDataManager* data_manager,
      const std::vector<AdaptiveLogInterval>& adaptive_logging_intervals,
      double high_recall_cutoff_percentage)
      : data_manager(data_manager),
        adaptive_logging_intervals(adaptive_logging_intervals),
        high_recall_cutoff_percentage(high_recall_cutoff_percentage) {
  }

  void init_log_file();

  void close_log_file();

  std::string get_observation_data_str(
      idx_t query_idx,
      int nstep,
      int ndis,
      int total_insertions,
      double elapsed,
      float first_nn_dis,
      float recall_k);

  void flush_all_observations_to_log(std::string* observations, int n);

  int get_adaptive_interval(float recall) {
    for (const auto& ri : adaptive_logging_intervals) {
      if (recall >= ri.min_recall && recall < ri.max_recall)
        return ri.interval;
    }
    return adaptive_logging_intervals.back().interval;  // default fallback
  }

} DeclarativeRecallDataCollectorHNSW;


typedef struct DARTHPlusPredictorHNSW {
  DeclarativeRecallDataManager* data_manager = nullptr;

  FILE* log_file = nullptr;
  std::vector<std::string> log_rows;  // one per query, see append_format
  bool per_prediction_logging = false;

  double target_recall = 0.90;

  int initial_prediction_interval = 2000, min_prediction_interval = 100;

  // DARTH+ estimates recall with the regression model. With lower bounds, once
  // that estimate reaches the target, the lower-quantile model takes over.
  bool use_lower_bound = false;
  LGBMPredictor* regression_model = nullptr;
  LGBMPredictor* lower_quantile_model = nullptr;

  DARTHPlusPredictorHNSW(
      DeclarativeRecallDataManager* data_manager,
      double target_recall,
      int initial_prediction_interval,
      int min_prediction_interval,
      bool per_prediction_logging,
      char* regression_model_path,
      char* lower_quantile_model_path = nullptr) {
    if (!regression_model_path)
      throw std::runtime_error("Regression model path is null");
    regression_model = new LGBMPredictor(regression_model_path);
    if (lower_quantile_model_path) {
      lower_quantile_model = new LGBMPredictor(lower_quantile_model_path);
      use_lower_bound = true;
    }

    this->data_manager = data_manager;
    this->target_recall = target_recall;
    this->initial_prediction_interval = initial_prediction_interval;
    this->min_prediction_interval = min_prediction_interval;
    this->per_prediction_logging = per_prediction_logging;
  }

  // Endor change: the models were never freed, so every predictor leaked its two LightGBM
  // boosters. It owns them now, and is not copied.
  ~DARTHPlusPredictorHNSW() {
    delete regression_model;
    delete lower_quantile_model;
  }
  DARTHPlusPredictorHNSW(const DARTHPlusPredictorHNSW&) = delete;
  DARTHPlusPredictorHNSW& operator=(const DARTHPlusPredictorHNSW&) = delete;

  void init_log_file() {
    if (!data_manager->log_filename) {
      return;
    }

    log_file = fopen(data_manager->log_filename, "w");
    if (!log_file) {
      printf("Error opening recall data log file\n");
      exit(1);
    }

    fprintf(log_file, "qid,");

    if (data_manager->use_query_dim_features && !data_manager->query_dim_features.empty()) {
      for (int i = 0; i < data_manager->total_query_dim_features; i++) {
        fprintf(log_file, "%s,", data_manager->query_dim_features_names[i]);
      }
    }

    fprintf(log_file, "step,");
    fprintf(log_file, "dists,");
    fprintf(log_file, "elaps_ms,");
    fprintf(log_file, "inserts,");

    fprintf(log_file, "first_nn_dist,");

    fprintf(log_file, "nn_dist,");
    fprintf(log_file, "avg_dist,");
    fprintf(log_file, "furthest_dist,");

    fprintf(log_file, "variance,");
    fprintf(log_file, "median,");

    fprintf(log_file, "percentile_25,");
    fprintf(log_file, "percentile_75,");

    fprintf(log_file, "r_current_interval,");
    fprintf(log_file, "r_predictor_calls,");
    fprintf(log_file, "r_predictor_time_ms,");


    fprintf(log_file, "r_actual,");
    // fprintf(log_file, "r_predicted");
    fprintf(log_file, "r_lower,");
    fprintf(log_file, "r_upper");

    fprintf(log_file, "\n");
    log_rows.assign(data_manager->nq, "");
  }

  void close_log_file() {
    write_rows_and_close(log_file, log_rows);
  }

  float predict_recall(
      idx_t query_idx,
      int nstep,
      int ndis,
      int total_insertions,
      double elapsed,
      float first_nn_dis,
      int query_predictor_calls,
      int* prediction_interval,
      double* predictor_time,
      float* lower_bound_out,
      float* upper_bound_out,
      char* quantile_regression_mode) {
    if (total_insertions < data_manager->k) {
      return 0.0;
    }

    if (!prediction_interval || !predictor_time || !lower_bound_out || !upper_bound_out || !quantile_regression_mode) {
      throw std::runtime_error("predict_recall: null pointer argument");
    }

    double predictor_start_time = data_manager->elapsed_secs();

    float nn_dist = data_manager->get_nearest_dist_of_query(query_idx);
    float furthest_dist = data_manager->get_furthest_dist_of_query(query_idx);
    float avg_dist = data_manager->get_avg_dist_of_query(query_idx);
    float variance = data_manager->get_variance_of_query(query_idx);
    float median = data_manager->get_percentile_of_query(query_idx, 0.50);
    float percentile_25 = data_manager->get_percentile_of_query(query_idx, 0.25);
    float percentile_75 = data_manager->get_percentile_of_query(query_idx, 0.75);

    const int query_dim_feats = data_manager->use_query_dim_features ? data_manager->total_query_dim_features : 0;

    std::vector<double> all_data_vec;
    all_data_vec.push_back((double)nstep);
    all_data_vec.push_back((double)ndis);
    all_data_vec.push_back((double)total_insertions);
    all_data_vec.push_back((double)first_nn_dis);
    all_data_vec.push_back(nn_dist);
    all_data_vec.push_back(avg_dist);
    all_data_vec.push_back(furthest_dist);
    all_data_vec.push_back(variance);
    all_data_vec.push_back(median);
    all_data_vec.push_back(percentile_25);
    all_data_vec.push_back(percentile_75);

    for (int i = 0; i < query_dim_feats; i++) {
      all_data_vec.push_back((double)data_manager->query_dim_features[query_idx][i]);
    }
    const int num_feats = (int)all_data_vec.size();
    const double* data = all_data_vec.data();

    double upper_bound = 1.0;
    double lower_bound = 0.0;
    double avg_recall = 0.0;
    float predicted_recall = 0.0;
    if (!use_lower_bound) {
      double pred = regression_model->predict(data, num_feats);
      if (pred < 0.0) pred = 0.0;
      if (pred > 1.0) pred = 1.0;
      avg_recall = pred;
      lower_bound = pred;
      upper_bound = pred;
      predicted_recall = lower_bound;
    } else {
      if (*quantile_regression_mode == 'u') {  // upper
        avg_recall = regression_model->predict(data, num_feats);
        upper_bound = avg_recall;
        predicted_recall = avg_recall;
        if (predicted_recall >= target_recall) {
          lower_bound = lower_quantile_model->predict(data, num_feats);
          if (lower_bound < 0.0) lower_bound = 0.0;
          predicted_recall = lower_bound;
          *quantile_regression_mode = 'l';  // switch the mode if we are above target
        }
      } else if (*quantile_regression_mode == 'l') {  // lower
        lower_bound = lower_quantile_model->predict(data, num_feats);
        if (lower_bound < 0.0) lower_bound = 0.0;
        avg_recall = lower_bound;
        predicted_recall = lower_bound;
      }
    }

    *lower_bound_out = lower_bound;
    *upper_bound_out = upper_bound;
    predicted_recall = std::min(1.0f, std::max(0.0f, predicted_recall));

    if (data_manager->k == 1) {
      predicted_recall = predicted_recall >= 0.5 ? 1.0f : 0.0f;
    }

    float recall_diff = (float)(target_recall - avg_recall);
    if (recall_diff < 0.0f) recall_diff = 0.0f;
    if (recall_diff > 1.0f) recall_diff = 1.0f;

    int next_interval = (int)std::lround(min_prediction_interval + (initial_prediction_interval - min_prediction_interval) * recall_diff);
    if (next_interval < min_prediction_interval) next_interval = min_prediction_interval;
    if (next_interval > initial_prediction_interval) next_interval = initial_prediction_interval;
    *prediction_interval = next_interval;

    double predictor_end_time = data_manager->elapsed_secs();
    *predictor_time += predictor_end_time - predictor_start_time;

    // This logging is only for debugging purposes and may be used only when no multithreading is used
    if (log_file && per_prediction_logging) {
      double actual_recall_k = data_manager->get_recallk(query_idx);

      append_format(log_rows[query_idx], "%lld,", (long long)query_idx);

      if (data_manager->use_query_dim_features && !data_manager->query_dim_features.empty()) {
        for (int i = 0; i < data_manager->total_query_dim_features; i++) {
          append_format(log_rows[query_idx], "%f,", data_manager->query_dim_features[query_idx][i]);
        }
      }

      append_format(log_rows[query_idx], "%d,", nstep);
      append_format(log_rows[query_idx], "%d,", ndis);
      append_format(log_rows[query_idx], "%f,", elapsed * 1000);
      append_format(log_rows[query_idx], "%d,", total_insertions);

      append_format(log_rows[query_idx], "%f,", first_nn_dis);
      append_format(log_rows[query_idx], "%f,", nn_dist);
      append_format(log_rows[query_idx], "%f,", avg_dist);
      append_format(log_rows[query_idx], "%f,", furthest_dist);

      append_format(log_rows[query_idx], "%f,", variance);
      append_format(log_rows[query_idx], "%f,", median);

      append_format(log_rows[query_idx], "%f,", percentile_25);
      append_format(log_rows[query_idx], "%f,", percentile_75);

      append_format(log_rows[query_idx], "%d,", *prediction_interval);
      append_format(log_rows[query_idx], "%d,", query_predictor_calls);
      append_format(log_rows[query_idx], "%f,", *predictor_time * 1000);


      append_format(log_rows[query_idx], "%f,", actual_recall_k);

      append_format(log_rows[query_idx], "%f,", *lower_bound_out);
      append_format(log_rows[query_idx], "%f", *upper_bound_out);
      append_format(log_rows[query_idx], "\n");
    }

    return predicted_recall;
  }

  void log_final_recall_result(
      idx_t query_idx,
      int nstep,
      int ndis,
      int total_insertions,
      double elapsed,
      float first_nn_dis,
      // double last_predicted_recall,
      float last_lower_bound,
      float last_upper_bound,
      int prediction_interval,
      int query_predictor_calls,
      double predictor_time) {
    if (!log_file || per_prediction_logging) {
      return;
    }

    append_format(log_rows[query_idx], "%lld,", (long long)query_idx);

    if (data_manager->use_query_dim_features && !data_manager->query_dim_features.empty()) {
      for (int i = 0; i < data_manager->total_query_dim_features; i++) {
        append_format(log_rows[query_idx], "%f,", data_manager->query_dim_features[query_idx][i]);
      }
    }

    append_format(log_rows[query_idx], "%d,", nstep);
    append_format(log_rows[query_idx], "%d,", ndis);
    append_format(log_rows[query_idx], "%f,", elapsed * 1000);
    append_format(log_rows[query_idx], "%d,", total_insertions);

    append_format(log_rows[query_idx], "%f,", first_nn_dis);

    append_format(log_rows[query_idx], "%f,", data_manager->get_nearest_dist_of_query(query_idx));
    append_format(log_rows[query_idx], "%f,", data_manager->get_avg_dist_of_query(query_idx));
    append_format(log_rows[query_idx], "%f,", data_manager->get_furthest_dist_of_query(query_idx));
    append_format(log_rows[query_idx], "%f,", data_manager->get_variance_of_query(query_idx));
    append_format(log_rows[query_idx], "%f,", data_manager->get_percentile_of_query(query_idx, 0.50));
    append_format(log_rows[query_idx], "%f,", data_manager->get_percentile_of_query(query_idx, 0.25));
    append_format(log_rows[query_idx], "%f,", data_manager->get_percentile_of_query(query_idx, 0.75));

    append_format(log_rows[query_idx], "%d,", prediction_interval);
    append_format(log_rows[query_idx], "%d,", query_predictor_calls);
    append_format(log_rows[query_idx], "%f,", predictor_time * 1000);


    append_format(log_rows[query_idx], "%f,", data_manager->get_recallk(query_idx));
    // append_format(log_rows[query_idx], "%f\n", last_predicted_recall);
    append_format(log_rows[query_idx], "%f,", last_lower_bound);
    append_format(log_rows[query_idx], "%f", last_upper_bound);

    append_format(log_rows[query_idx], "\n");
  }

} DARTHPlusPredictorHNSW;

/*
IVF Stuff below!
*/

typedef struct DeclarativeRecallDataCollectorIVF {
  DeclarativeRecallDataManager* dataManager = nullptr;
  FILE* log_file = nullptr;

  // The first observation of a query is logged right away; the adaptive
  // intervals take over from there.
  int logging_interval = 1;

  const std::vector<AdaptiveLogInterval> adaptive_logging_intervals;
  double high_recall_cutoff_percentage = 30.0;

  DeclarativeRecallDataCollectorIVF() {}

  DeclarativeRecallDataCollectorIVF(
      DeclarativeRecallDataManager* dataManager,
      const std::vector<AdaptiveLogInterval>& adaptive_logging_intervals,
      double high_recall_cutoff_percentage)
      : dataManager(dataManager),
        adaptive_logging_intervals(adaptive_logging_intervals),
        high_recall_cutoff_percentage(high_recall_cutoff_percentage) {
  }

  int get_adaptive_interval(float recall) {
    for (const auto& ri : adaptive_logging_intervals) {
      if (recall >= ri.min_recall && recall < ri.max_recall)
        return ri.interval;
    }
    return adaptive_logging_intervals.back().interval;  // default fallback
  }

  void init_log_file();

  void close_log_file();

  std::string get_observation_data_str(
      idx_t query_idx,
      int nstep,
      int ndis,
      int total_insertions,
      double elapsed,
      float first_nn_dis,
      std::vector<float> centroid_distances,
      float recall_k) {
    std::string observation_data = "";

    if (!log_file || total_insertions < dataManager->k) {
      return observation_data;
    }

    double feature_collection_time_start = dataManager->elapsed_secs();

    observation_data += std::to_string(query_idx) + ",";

    // add the query dims if they are available and precomputed:
    if (dataManager->use_query_dim_features && !dataManager->query_dim_features.empty()) {
      for (int i = 0; i < dataManager->total_query_dim_features; i++) {
        observation_data += std::to_string(dataManager->query_dim_features[query_idx][i]) + ",";
      }
    }

    observation_data += std::to_string(nstep) + ",";
    observation_data += std::to_string(ndis) + ",";
    observation_data += std::to_string(elapsed * 1000) + ",";
    observation_data += std::to_string(total_insertions) + ",";
    observation_data += std::to_string(first_nn_dis) + ",";

    float curr_centroid_dist =
        centroid_distance_at_step(centroid_distances, nstep);
    observation_data += std::to_string(curr_centroid_dist) + ",";

    float nn_dist = dataManager->get_nearest_dist_of_query(query_idx);
    float avg_dist = dataManager->get_avg_dist_of_query(query_idx);
    float furthest_dist = dataManager->get_furthest_dist_of_query(query_idx);
    observation_data += std::to_string(nn_dist) + ",";
    observation_data += std::to_string(avg_dist) + ",";
    observation_data += std::to_string(furthest_dist) + ",";

    float perc_25 = dataManager->get_percentile_of_query(query_idx, 0.25);
    float perc_50 = dataManager->get_percentile_of_query(query_idx, 0.50);
    float perc_75 = dataManager->get_percentile_of_query(query_idx, 0.75);
    observation_data += std::to_string(perc_25) + ",";
    observation_data += std::to_string(perc_50) + ",";
    observation_data += std::to_string(perc_75) + ",";

    float variance = dataManager->get_variance_of_query(query_idx);
    observation_data += std::to_string(variance) + ",";

    double feature_collection_time_end = dataManager->elapsed_secs();
    double feature_collection_time =
        (feature_collection_time_end - feature_collection_time_start) *
        1000;
    observation_data += std::to_string(feature_collection_time) + ",";

    observation_data += std::to_string(recall_k) + "\n";

    return observation_data;
  }

  void flush_all_observations_to_log(std::string* observations, int n) {
    if (!log_file) {
      return;
    }

    for (int i = 0; i < n; i++) {
      fprintf(log_file, "%s", observations[i].c_str());
    }
  }

} DeclarativeRecallDataCollectorIVF;


typedef struct DARTHPlusPredictorIVF {
  DeclarativeRecallDataManager* data_manager = nullptr;

  FILE* log_file = nullptr;
  std::vector<std::string> log_rows;  // one per query, see append_format
  bool per_prediction_logging = false;

  double target_recall = 0.90;

  int initial_prediction_interval = 2000, min_prediction_interval = 100;

  // DARTH+ estimates recall with the regression model. With lower bounds, once
  // that estimate reaches the target, the lower-quantile model takes over.
  bool use_lower_bound = false;
  LGBMPredictor* regression_model = nullptr;
  LGBMPredictor* lower_quantile_model = nullptr;

  DARTHPlusPredictorIVF(
      DeclarativeRecallDataManager* data_manager,
      double target_recall,
      int initial_prediction_interval,
      int min_prediction_interval,
      bool per_prediction_logging,
      char* regression_model_path,
      char* lower_quantile_model_path = nullptr) {
    if (!regression_model_path)
      throw std::runtime_error("Regression model path is null");
    regression_model = new LGBMPredictor(regression_model_path);
    if (lower_quantile_model_path) {
      lower_quantile_model = new LGBMPredictor(lower_quantile_model_path);
      use_lower_bound = true;
    }

    this->data_manager = data_manager;
    this->target_recall = target_recall;
    this->initial_prediction_interval = initial_prediction_interval;
    this->min_prediction_interval = min_prediction_interval;
    this->per_prediction_logging = per_prediction_logging;
  }

  // Endor change: the models were never freed, so every predictor leaked its two LightGBM
  // boosters. It owns them now, and is not copied.
  ~DARTHPlusPredictorIVF() {
    delete regression_model;
    delete lower_quantile_model;
  }
  DARTHPlusPredictorIVF(const DARTHPlusPredictorIVF&) = delete;
  DARTHPlusPredictorIVF& operator=(const DARTHPlusPredictorIVF&) = delete;

  void init_log_file() {
    if (!data_manager->log_filename) {
      return;
    }

    log_file = fopen(data_manager->log_filename, "w");
    if (!log_file) {
      printf("Error opening recall data log file\n");
      exit(1);
    }

    fprintf(log_file, "qid,");

    if (data_manager->use_query_dim_features && !data_manager->query_dim_features.empty()) {
      for (int i = 0; i < data_manager->total_query_dim_features; i++) {
        fprintf(log_file, "%s,", data_manager->query_dim_features_names[i]);
      }
    }

    fprintf(log_file, "step,");
    fprintf(log_file, "dists,");
    fprintf(log_file, "elaps_ms,");
    fprintf(log_file, "inserts,");

    fprintf(log_file, "first_nn_dist,");
    fprintf(log_file, "curr_centroid_dist,");

    fprintf(log_file, "nn_dist,");
    fprintf(log_file, "avg_dist,");
    fprintf(log_file, "furthest_dist,");

    fprintf(log_file, "variance,");
    fprintf(log_file, "median,");

    fprintf(log_file, "percentile_25,");
    fprintf(log_file, "percentile_75,");

    fprintf(log_file, "r_current_interval,");
    fprintf(log_file, "r_predictor_calls,");
    fprintf(log_file, "r_predictor_time_ms,");


    fprintf(log_file, "r_actual,");
    // fprintf(log_file, "r_predicted");
    fprintf(log_file, "r_lower,");
    fprintf(log_file, "r_upper");

    fprintf(log_file, "\n");
    log_rows.assign(data_manager->nq, "");
  }

  void close_log_file() {
    write_rows_and_close(log_file, log_rows);
  }

  float predict_recall(
      idx_t query_idx,
      int nstep,
      int ndis,
      int total_insertions,
      double elapsed,
      float first_nn_dis,
      int query_predictor_calls,
      int* prediction_interval,
      double* predictor_time,
      float* lower_bound_out,
      float* upper_bound_out,
      char* quantile_regression_mode,
      std::vector<float> centroid_distances) {
    if (total_insertions < data_manager->k) {
      return 0.0;
    }

    if (!prediction_interval || !predictor_time || !lower_bound_out || !upper_bound_out || !quantile_regression_mode) {
      throw std::runtime_error("predict_recall: null pointer argument");
    }

    double predictor_start_time = data_manager->elapsed_secs();

    float nn_dist = data_manager->get_nearest_dist_of_query(query_idx);
    float furthest_dist = data_manager->get_furthest_dist_of_query(query_idx);
    float avg_dist = data_manager->get_avg_dist_of_query(query_idx);
    float variance = data_manager->get_variance_of_query(query_idx);
    float median = data_manager->get_percentile_of_query(query_idx, 0.50);
    float percentile_25 = data_manager->get_percentile_of_query(query_idx, 0.25);
    float percentile_75 = data_manager->get_percentile_of_query(query_idx, 0.75);

    const int query_dim_feats = data_manager->use_query_dim_features ? data_manager->total_query_dim_features : 0;

    std::vector<double> all_data_vec;
    all_data_vec.push_back((double)nstep);
    all_data_vec.push_back((double)ndis);
    all_data_vec.push_back((double)total_insertions);
    all_data_vec.push_back((double)first_nn_dis);
    all_data_vec.push_back(
        (double)centroid_distance_at_step(centroid_distances, nstep));
    all_data_vec.push_back(nn_dist);
    all_data_vec.push_back(avg_dist);
    all_data_vec.push_back(furthest_dist);
    all_data_vec.push_back(variance);
    all_data_vec.push_back(median);
    all_data_vec.push_back(percentile_25);
    all_data_vec.push_back(percentile_75);

    for (int i = 0; i < query_dim_feats; i++) {
      all_data_vec.push_back((double)data_manager->query_dim_features[query_idx][i]);
    }
    const int num_feats = (int)all_data_vec.size();
    const double* data = all_data_vec.data();

    double upper_bound = 1.0;
    double lower_bound = 0.0;
    double avg_recall = 0.0;
    float predicted_recall = 0.0;
    if (!use_lower_bound) {
      double pred = regression_model->predict(data, num_feats);
      if (pred < 0.0) pred = 0.0;
      if (pred > 1.0) pred = 1.0;
      avg_recall = pred;
      lower_bound = pred;
      upper_bound = pred;
      predicted_recall = lower_bound;
    } else {
      if (*quantile_regression_mode == 'u') {  // upper
        avg_recall = regression_model->predict(data, num_feats);
        upper_bound = avg_recall;
        predicted_recall = avg_recall;
        if (predicted_recall >= target_recall) {
          lower_bound = lower_quantile_model->predict(data, num_feats);
          if (lower_bound < 0.0) lower_bound = 0.0;
          predicted_recall = lower_bound;
          *quantile_regression_mode = 'l';  // switch the mode if we are above target
        }
      } else if (*quantile_regression_mode == 'l') {  // lower
        lower_bound = lower_quantile_model->predict(data, num_feats);
        if (lower_bound < 0.0) lower_bound = 0.0;
        avg_recall = lower_bound;
        predicted_recall = lower_bound;
      }
    }

    *lower_bound_out = lower_bound;
    *upper_bound_out = upper_bound;
    predicted_recall = std::min(1.0f, std::max(0.0f, predicted_recall));

    if (data_manager->k == 1) {
      predicted_recall = predicted_recall >= 0.5 ? 1.0f : 0.0f;
    }

    float recall_diff = (float)(target_recall - avg_recall);
    if (recall_diff < 0.0f) recall_diff = 0.0f;
    if (recall_diff > 1.0f) recall_diff = 1.0f;

    int next_interval = (int)std::lround(min_prediction_interval + (initial_prediction_interval - min_prediction_interval) * recall_diff);
    if (next_interval < min_prediction_interval) next_interval = min_prediction_interval;
    if (next_interval > initial_prediction_interval) next_interval = initial_prediction_interval;
    *prediction_interval = next_interval;

    double predictor_end_time = data_manager->elapsed_secs();
    *predictor_time += predictor_end_time - predictor_start_time;

    // This logging is only for debugging purposes and may be used only when no multithreading is used
    if (log_file && per_prediction_logging) {
      double actual_recall_k = data_manager->get_recallk(query_idx);

      append_format(log_rows[query_idx], "%lld,", (long long)query_idx);

      if (data_manager->use_query_dim_features && !data_manager->query_dim_features.empty()) {
        for (int i = 0; i < data_manager->total_query_dim_features; i++) {
          append_format(log_rows[query_idx], "%f,", data_manager->query_dim_features[query_idx][i]);
        }
      }

      append_format(log_rows[query_idx], "%d,", nstep);
      append_format(log_rows[query_idx], "%d,", ndis);
      append_format(log_rows[query_idx], "%f,", elapsed * 1000);
      append_format(log_rows[query_idx], "%d,", total_insertions);

      append_format(log_rows[query_idx], "%f,", first_nn_dis);
      append_format(
          log_rows[query_idx],
          "%f,",
          centroid_distance_at_step(centroid_distances, nstep));

      append_format(log_rows[query_idx], "%f,", nn_dist);
      append_format(log_rows[query_idx], "%f,", avg_dist);
      append_format(log_rows[query_idx], "%f,", furthest_dist);

      append_format(log_rows[query_idx], "%f,", variance);
      append_format(log_rows[query_idx], "%f,", median);

      append_format(log_rows[query_idx], "%f,", percentile_25);
      append_format(log_rows[query_idx], "%f,", percentile_75);

      append_format(log_rows[query_idx], "%d,", *prediction_interval);
      append_format(log_rows[query_idx], "%d,", query_predictor_calls);
      append_format(log_rows[query_idx], "%f,", *predictor_time * 1000);


      append_format(log_rows[query_idx], "%f,", actual_recall_k);

      append_format(log_rows[query_idx], "%f,", *lower_bound_out);
      append_format(log_rows[query_idx], "%f", *upper_bound_out);
      append_format(log_rows[query_idx], "\n");
    }

    return predicted_recall;
  }

  void log_final_recall_result(
      idx_t query_idx,
      int nstep,
      int ndis,
      int total_insertions,
      double elapsed,
      float first_nn_dis,
      // double last_predicted_recall,
      float last_lower_bound,
      float last_upper_bound,
      int prediction_interval,
      int query_predictor_calls,
      double predictor_time,
      std::vector<float> centroid_distances) {
    if (!log_file || per_prediction_logging) {
      return;
    }

    append_format(log_rows[query_idx], "%lld,", (long long)query_idx);

    if (data_manager->use_query_dim_features && !data_manager->query_dim_features.empty()) {
      for (int i = 0; i < data_manager->total_query_dim_features; i++) {
        append_format(log_rows[query_idx], "%f,", data_manager->query_dim_features[query_idx][i]);
      }
    }

    append_format(log_rows[query_idx], "%d,", nstep);
    append_format(log_rows[query_idx], "%d,", ndis);
    append_format(log_rows[query_idx], "%f,", elapsed * 1000);
    append_format(log_rows[query_idx], "%d,", total_insertions);

    append_format(log_rows[query_idx], "%f,", first_nn_dis);
    append_format(
        log_rows[query_idx],
        "%f,",
        centroid_distance_at_step(centroid_distances, nstep));

    append_format(log_rows[query_idx], "%f,", data_manager->get_nearest_dist_of_query(query_idx));
    append_format(log_rows[query_idx], "%f,", data_manager->get_avg_dist_of_query(query_idx));
    append_format(log_rows[query_idx], "%f,", data_manager->get_furthest_dist_of_query(query_idx));
    append_format(log_rows[query_idx], "%f,", data_manager->get_variance_of_query(query_idx));
    append_format(log_rows[query_idx], "%f,", data_manager->get_percentile_of_query(query_idx, 0.50));
    append_format(log_rows[query_idx], "%f,", data_manager->get_percentile_of_query(query_idx, 0.25));
    append_format(log_rows[query_idx], "%f,", data_manager->get_percentile_of_query(query_idx, 0.75));

    append_format(log_rows[query_idx], "%d,", prediction_interval);
    append_format(log_rows[query_idx], "%d,", query_predictor_calls);
    append_format(log_rows[query_idx], "%f,", predictor_time * 1000);


    append_format(log_rows[query_idx], "%f,", data_manager->get_recallk(query_idx));
    // append_format(log_rows[query_idx], "%f\n", last_predicted_recall);
    append_format(log_rows[query_idx], "%f,", last_lower_bound);
    append_format(log_rows[query_idx], "%f", last_upper_bound);

    append_format(log_rows[query_idx], "\n");
  }

} DARTHPlusPredictorIVF;

}  // namespace faiss
